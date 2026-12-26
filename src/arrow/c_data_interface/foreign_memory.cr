require "arrow-array"

module Arrow
  module CDataInterface
    # An `ArrowArray` moved out of its producer's struct. Lives outside the GC heap and
    # is released once the last buffer borrowed from it is.
    # :nodoc:
    struct ForeignOwner
      # Must come first: the queue of deferred releases links owners through it.
      @deferred : DeferredRelease
      @references : Atomic(Int32)
      @array : ArrowCABI::ArrowArray

      def initialize(@array)
        @deferred = DeferredRelease.new(PinKind::Import, 0_u64, 0_u64)
        @references = Atomic(Int32).new(1)
      end

      # Moves `c_array` out of its struct, leaving it marked as released. The result
      # holds one reference.
      def self.take(c_array : Pointer(ArrowCABI::ArrowArray)) : Pointer(ForeignOwner)
        raw = LibC.malloc(sizeof(ForeignOwner).to_u64)
        raise Error.new("malloc failed for an imported ArrowArray") if raw.null?
        owner = raw.as(Pointer(ForeignOwner))
        owner.value = new(c_array.value)
        c_array.value.release = Proc(ArrowCABI::ArrowArray*, Void).new(Pointer(Void).null, Pointer(Void).null)
        owner
      end

      def self.array(owner : Pointer(ForeignOwner)) : Pointer(ArrowCABI::ArrowArray)
        pointerof(owner.value.@array)
      end

      def self.retain(owner : Pointer(ForeignOwner)) : Nil
        pointerof(owner.value.@references).value.add(1, :relaxed)
      end

      def self.release(owner : Pointer(ForeignOwner)) : Nil
        destroy(owner) if last?(owner)
      end

      # A finalizer may interrupt code that holds a lock the producer's callback needs,
      # so leaves calling it to the next use of this module.
      def self.release_from_finalizer(owner : Pointer(ForeignOwner)) : Nil
        CDataInterface.push_deferred(owner.as(Pointer(DeferredRelease)), PinKind::Import, 0_u64) if last?(owner)
      end

      def self.destroy(owner : Pointer(ForeignOwner)) : Nil
        CDataInterface.release_array(array(owner))
        LibC.free(owner.as(Void*))
      end

      private def self.last?(owner : Pointer(ForeignOwner)) : Bool
        pointerof(owner.value.@references).value.sub(1, :acquire_release) == 1
      end
    end

    # Memory of a `ForeignOwner`, which its last release gives back. Does not count
    # towards the use of its pool, which only provides memory derived from it.
    # :nodoc:
    class ForeignAllocation < RawAllocation
      def initialize(pointer : Pointer(UInt8), capacity : Int64, pool : MemoryPool, @owner : Pointer(ForeignOwner))
        super(pointer, capacity, pool)
        ForeignOwner.retain(@owner)
      end

      def release : Nil
        previous = @refcount.sub(1, :acquire_release)
        if previous == 1
          @pointer = Pointer(UInt8).null
          ForeignOwner.release(@owner)
        elsif previous <= 0
          raise Error.new("Double release detected on RawAllocation")
        end
      end

      def release_from_finalizer : Nil
        return if @pointer.null?
        @pointer = Pointer(UInt8).null
        ForeignOwner.release_from_finalizer(@owner)
      end
    end

    # Where the buffers of an import come from and go to: borrowed from `owner` if there
    # is one, else copied into `pool`.
    # :nodoc:
    struct ImportSource
      # Smaller buffers cost less to copy than to track.
      private MIN_BORROWED = 2048

      getter pool : MemoryPool

      def initialize(@pool, @owner : Pointer(ForeignOwner) = Pointer(ForeignOwner).null)
      end

      # Returns `bytes` bytes at `pointer`, which must hold values of `alignment` bytes.
      def buffer(pointer : Pointer(UInt8), bytes : Int64, alignment : Int32) : AlignedBuffer
        if !@owner.null? && bytes >= MIN_BORROWED && pointer.address % alignment == 0
          return AlignedBuffer.new(ForeignAllocation.new(pointer, bytes, @pool, @owner), 0_i64, bytes)
        end
        copy = AlignedBuffer.allocate(bytes, pool: @pool, zero: false)
        AlignedLibC.memcpy(copy.data_ptr.as(Void*), pointer.as(Void*), bytes.to_u64) if bytes > 0
        copy
      end
    end
  end
end
