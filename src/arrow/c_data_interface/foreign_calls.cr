require "c/pthread"

module Arrow
  module CDataInterface
    # Runs exported stream callbacks for threads Crystal did not create.
    #
    # Crystal code cannot run on such a thread: neither the GC nor the scheduler knows
    # it. The calling thread instead queues a request that lives on its own stack and
    # sleeps on a condition variable until a service thread, which Crystal did create,
    # has answered it. The caller's side only uses libc.
    # :nodoc:
    module ForeignCalls
      # Service threads that may sleep between calls before others exit.
      private MAX_IDLE = 4

      private EIO = 5

      private UNAVAILABLE = "Crystal ArrowArrayStream cannot be read from a thread unknown to Crystal without execution contexts"

      enum Kind : UInt8
        GetSchema
        GetNext
        GetLastError
      end

      # A request, kept on the stack of the thread that waits for it.
      struct Call
        getter kind : Kind
        getter stream : Pointer(ArrowCABI::ArrowArrayStream)
        getter target : Pointer(Void)
        property result = 0
        property message = Pointer(LibC::Char).null
        property? done = false
        property next_call = Pointer(Call).null
        @finished = uninitialized LibC::PthreadCondT

        def initialize(@kind, @stream, @target)
        end
      end

      @@start_lock = Sync::Mutex.new
      @@started = Atomic(Bool).new(false)

      # `@@lock` guards everything below. No GC allocation happens while it is held.
      @@lock = uninitialized LibC::PthreadMutexT
      @@wake = uninitialized LibC::PthreadCondT
      @@first = Pointer(Call).null
      @@last = Pointer(Call).null
      @@idle = 0
      @@starting = 0

      # Makes foreign calls possible. Must run on a thread Crystal created.
      def self.start : Nil
        {% if Fiber.has_constant?(:ExecutionContext) %}
          return if @@started.get(:acquire)
          @@start_lock.synchronize do
            return if @@started.get(:acquire)
            return unless LibC.pthread_mutex_init(pointerof(@@lock), Pointer(LibC::PthreadMutexattrT).null) == 0
            return unless LibC.pthread_cond_init(pointerof(@@wake), Pointer(LibC::PthreadCondattrT).null) == 0
            @@starting = 1
            @@started.set(true, :release) if start_thread
          end
        {% end %}
      end

      # Sends a call to a service thread and waits for the result.
      def self.perform(kind : Kind, stream : Pointer(ArrowCABI::ArrowArrayStream), target : Pointer(Void)) : Int32
        return EIO unless @@started.get(:acquire)
        call = Call.new(kind, stream, target)
        return EIO unless submit(pointerof(call))
        call.result
      end

      # Asks a service thread for the last error message of `stream`.
      def self.last_error(stream : Pointer(ArrowCABI::ArrowArrayStream)) : Pointer(LibC::Char)
        unavailable = UNAVAILABLE.to_unsafe.as(Pointer(LibC::Char))
        return unavailable unless @@started.get(:acquire)
        call = Call.new(Kind::GetLastError, stream, Pointer(Void).null)
        return unavailable unless submit(pointerof(call))
        call.message
      end

      # Has a service thread perform the queued releases, if there is one.
      def self.wake_for_releases : Nil
        return unless @@started.get(:acquire)
        LibC.pthread_mutex_lock(pointerof(@@lock))
        LibC.pthread_cond_signal(pointerof(@@wake))
        LibC.pthread_mutex_unlock(pointerof(@@lock))
      end

      private def self.submit(call : Pointer(Call)) : Bool
        finished = pointerof(call.value.@finished)
        return false unless LibC.pthread_cond_init(finished, Pointer(LibC::PthreadCondattrT).null) == 0

        LibC.pthread_mutex_lock(pointerof(@@lock))
        if @@last.null?
          @@first = call
        else
          @@last.value.next_call = call
        end
        @@last = call
        LibC.pthread_cond_signal(pointerof(@@wake))
        until call.value.done?
          LibC.pthread_cond_wait(finished, pointerof(@@lock))
        end
        LibC.pthread_mutex_unlock(pointerof(@@lock))
        LibC.pthread_cond_destroy(finished)
        true
      end

      {% if Fiber.has_constant?(:ExecutionContext) %}
        # Fibers spawned by a producer run here, because the thread of the default
        # context may be blocked in the very C function that pulls the stream.
        private def self.spawn_context : Fiber::ExecutionContext
          @@spawn_context ||= Fiber::ExecutionContext::Parallel.new("arrow-ffi-spawn", Math.max(2, System.cpu_count.to_i32))
        end

        @@spawn_context : Fiber::ExecutionContext::Parallel?

        # Expects `@@starting` to count the new thread already.
        private def self.start_thread : Bool
          Fiber::ExecutionContext::Isolated.new("arrow-ffi", spawn_context) { serve }
          true
        rescue
          false
        end

        private def self.serve : Nil
          LibC.pthread_mutex_lock(pointerof(@@lock))
          @@starting -= 1
          loop do
            call = @@first
            if call.null?
              if CDataInterface.deferred_releases?
                LibC.pthread_mutex_unlock(pointerof(@@lock))
                CDataInterface.drain_deferred_releases
                LibC.pthread_mutex_lock(pointerof(@@lock))
                next
              end
              break if @@idle >= MAX_IDLE
              @@idle += 1
              GC.syscall { LibC.pthread_cond_wait(pointerof(@@wake), pointerof(@@lock)) }
              @@idle -= 1
              next
            end

            @@first = call.value.next_call
            @@last = Pointer(Call).null if @@first.null?
            # A producer may itself wait for a foreign thread that pulls another
            # stream, so somebody has to be left to answer that.
            short_handed = @@idle + @@starting == 0
            @@starting += 1 if short_handed
            LibC.pthread_mutex_unlock(pointerof(@@lock))

            failed_to_start = short_handed && !start_thread
            answer(call)

            LibC.pthread_mutex_lock(pointerof(@@lock))
            @@starting -= 1 if failed_to_start
            call.value.done = true
            # The caller cannot return and drop `call` before the lock is released.
            LibC.pthread_cond_signal(pointerof(call.value.@finished))
          end
          LibC.pthread_mutex_unlock(pointerof(@@lock))
        end

        private def self.answer(call : Pointer(Call)) : Nil
          stream = call.value.stream
          case call.value.kind
          in .get_schema?
            call.value.result = CDataInterface.stream_get_schema_cb(stream, call.value.target.as(Pointer(ArrowCABI::ArrowSchema)))
          in .get_next?
            call.value.result = CDataInterface.stream_get_next_cb(stream, call.value.target.as(Pointer(ArrowCABI::ArrowArray)))
          in .get_last_error?
            call.value.message = CDataInterface.stream_get_last_error_cb(stream)
          end
        end
      {% end %}
    end
  end
end
