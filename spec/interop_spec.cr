require "./spec_helper"

private alias CABI = Arrow::ArrowCABI
private alias CData = Arrow::CDataInterface

private def int_column(values : Array(Int64?), pool : Arrow::MemoryPool) : Arrow::ColumnArray
  Arrow::Int64Array.from_nullable(values, pool: pool)
end

private def one_column_batch(name : String, column : Arrow::ColumnArray) : Arrow::RecordBatch
  Arrow::RecordBatch.new(Arrow::Schema.new([Arrow::Field.new(name, column.data_type)]), [column] of Arrow::ColumnArray)
end

# Exports `batch`, lets the block tamper with the C structs, then imports it.
private def reimport(batch : Arrow::RecordBatch, pool : Arrow::MemoryPool, & : Pointer(CABI::ArrowSchema), Pointer(CABI::ArrowArray) ->) : Arrow::RecordBatch
  c_schema, c_array = CData.export_batch(batch, pool)
  begin
    yield pointerof(c_schema), pointerof(c_array)
    CData.import_batch(pointerof(c_schema), pointerof(c_array), pool)
  ensure
    CData.release_array(pointerof(c_array))
    CData.release_schema(pointerof(c_schema))
  end
end

private def expect_clean(pool : Arrow::MemoryPool) : Nil
  CData.live_export_pins.should eq(0) # Also performs releases queued by foreign threads.
  pool.trim_cache
  pool.used_bytes.should eq(0)
end

# Runs the release callbacks on a thread Crystal and its GC do not know about,
# as a multi-threaded C++ consumer does.
private struct ForeignRelease
  getter array : CABI::ArrowArray*
  getter schema : CABI::ArrowSchema*
  getter stream : CABI::ArrowArrayStream*

  def initialize(@array, @schema, @stream)
  end

  def run : Nil
    task = self
    main = ->(arg : Void*) do
      t = arg.as(ForeignRelease*).value
      t.array.value.release.call(t.array)
      t.schema.value.release.call(t.schema)
      t.stream.value.release.call(t.stream)
      Pointer(Void).null
    end
    thread = uninitialized LibC::PthreadT
    LibC.pthread_create(pointerof(thread), Pointer(LibC::PthreadAttrT).null, main, pointerof(task).as(Void*)).should eq(0)
    LibC.pthread_join(thread, Pointer(Void*).null).should eq(0)
  end
end

# Reads an exported stream of int64 columns to its end on a thread Crystal and its GC do
# not know about, then releases it there. That thread only uses `State`, which is not in
# the GC heap.
private class ForeignPull
  struct State
    property stream : CABI::ArrowArrayStream
    property columns = 0_i64
    property batches = 0
    property sum = 0_i64
    property error = StaticArray(UInt8, 64).new(0_u8)
    property? failed = false

    def initialize(@stream)
    end
  end

  @state : State*
  @thread = uninitialized LibC::PthreadT

  def initialize(stream : CABI::ArrowArrayStream)
    @state = LibC.malloc(sizeof(State)).as(State*)
    @state.value = State.new(stream)
  end

  def start : Nil
    main = ->(arg : Void*) do
      ForeignPull.read_all(arg.as(State*))
      Pointer(Void).null
    end
    LibC.pthread_create(pointerof(@thread), Pointer(LibC::PthreadAttrT).null, main, @state.as(Void*)).should eq(0)
  end

  # Blocks this thread, as a C function that uses its own threads does.
  def join : Nil
    LibC.pthread_join(@thread, Pointer(Void*).null).should eq(0)
  end

  delegate columns, batches, sum, to: @state.value

  def failed_with : String?
    String.new(@state.value.error.to_unsafe) if @state.value.failed?
  end

  def self.read_all(state : State*) : Nil
    stream = pointerof(state.value.@stream)
    schema = CABI::ArrowSchema.new
    return fail(state, stream) unless stream.value.get_schema.call(stream, pointerof(schema)) == 0
    state.value.columns = schema.n_children
    schema.release.call(pointerof(schema))
    loop do
      array = CABI::ArrowArray.new
      return fail(state, stream) unless stream.value.get_next.call(stream, pointerof(array)) == 0
      break if array.release.pointer.null?
      values = array.children[0].value.buffers[1].as(Int64*)
      i = 0_i64
      while i < array.length
        state.value.sum = state.value.sum &+ values[i]
        i &+= 1
      end
      state.value.batches = state.value.batches &+ 1
      array.release.call(pointerof(array))
    end
    stream.value.release.call(stream)
  end

  private def self.fail(state : State*, stream : CABI::ArrowArrayStream*) : Nil
    message = stream.value.get_last_error.call(stream)
    state.value.failed = true
    target = pointerof(state.value.@error).as(UInt8*)
    i = 0
    while i < 63 && message[i] != 0
      target[i] = message[i]
      i &+= 1
    end
    stream.value.release.call(stream)
  end
end

# A batch of an int64 column `i` and a string column `s` with 32-bit offsets, both of 1000
# rows, in memory of its own. Counts how often it was released.
private class ForeignProducer
  LENGTH = 1000

  getter values = Slice(Int64).new(LENGTH, &.to_i64)
  getter offsets = Slice(Int32).new(LENGTH + 1) { |i| i * 30 }
  getter array = CABI::ArrowArray.new
  getter text : Bytes = (0...LENGTH).join { |i| "a value of thirty bytes: #{i.to_s.rjust(5, '0')}" }.to_slice
  @released = Slice(Int32).new(1)
  @buffers : Slice(Void*)
  @columns = Slice(CABI::ArrowArray).new(2) { CABI::ArrowArray.new }
  @children : Slice(CABI::ArrowArray*)

  def initialize
    null = Pointer(Void).null
    @buffers = Slice[null, @values.to_unsafe.as(Void*), null, @offsets.to_unsafe.as(Void*), @text.to_unsafe.as(Void*), null]
    ignored = ->(array : CABI::ArrowArray*) { array.value.release = Proc(CABI::ArrowArray*, Void).new(Pointer(Void).null, Pointer(Void).null) }
    2.times do |i|
      column = CABI::ArrowArray.new
      column.length = LENGTH
      column.n_buffers = 2 + i
      column.buffers = @buffers.to_unsafe + i * 2
      column.release = ignored
      @columns[i] = column
    end
    @children = Slice[@columns.to_unsafe, @columns.to_unsafe + 1]
    @array.length = LENGTH
    @array.n_buffers = 1
    @array.buffers = @buffers.to_unsafe + 5
    @array.n_children = 2
    @array.children = @children.to_unsafe
    @array.private_data = @released.to_unsafe.as(Void*)
    @array.release = ->(array : CABI::ArrowArray*) do
      array.value.private_data.as(Int32*).value += 1
      array.value.release = Proc(CABI::ArrowArray*, Void).new(Pointer(Void).null, Pointer(Void).null)
    end
  end

  def releases : Int32
    @released[0]
  end

  def release : Nil
    CData.release_array(pointerof(@array))
  end

  def import(pool : Arrow::MemoryPool, *, move : Bool) : Arrow::RecordBatch
    schema = Arrow::Schema.new([Arrow::Field.new("i", Arrow::DataType.int64), Arrow::Field.new("s", Arrow::DataType.utf8_view)])
    c_schema = CData.export_schema(schema)
    c_schema.children[1].value.format = "u".to_unsafe.as(LibC::Char*)
    begin
      CData.import_batch(pointerof(c_schema), pointerof(@array), pool, move: move)
    ensure
      CData.release_schema(pointerof(c_schema))
    end
  end
end

private def lay_out(values : Array(Bytes), type : T.class, skipped : Int32) : {Slice(T), Bytes} forall T
  data = IO::Memory.new
  data.write(Bytes.new(skipped, 0xEE_u8))
  offsets = [T.new(0)] * skipped
  offsets << T.new(skipped)
  values.each do |value|
    data.write(value)
    offsets << T.new(data.size)
  end
  # Exactly sized, so that reading past the end can be noticed.
  {Slice.new(offsets.to_unsafe, offsets.size), data.to_slice.dup}
end

# Imports `values` laid out with offsets, after `skipped` further rows and bytes.
private def import_binary(values, mask, large, skipped, pool, move) : Arrow::BinaryViewArray
  offsets, data = if large
                    wide, bytes = lay_out(values, Int64, skipped)
                    {wide.to_unsafe.as(Void*), bytes}
                  else
                    narrow, bytes = lay_out(values, Int32, skipped)
                    {narrow.to_unsafe.as(Void*), bytes}
                  end
  bits = Bytes.new((values.size + skipped + 7) // 8)
  mask.try &.each_with_index { |valid, i| bits[(i + skipped) // 8] |= 1_u8 << ((i + skipped) % 8) if valid }
  buffers = Slice[mask ? bits.to_unsafe.as(Void*) : Pointer(Void).null, offsets, data.to_unsafe.as(Void*)]
  array = CABI::ArrowArray.new
  array.length = values.size
  array.offset = skipped
  array.null_count = -1
  array.n_buffers = 3
  array.buffers = buffers.to_unsafe
  # Keeps the buffers reachable for as long as the array is in use.
  array.private_data = Box.box({buffers, bits, data})
  ALIVE << array.private_data
  array.release = ->(c_array : CABI::ArrowArray*) do
    ALIVE.delete(c_array.value.private_data)
    c_array.value.release = Proc(CABI::ArrowArray*, Void).new(Pointer(Void).null, Pointer(Void).null)
  end

  c_schema = CData.export_field(Arrow::Field.new("b", Arrow::DataType.binary_view))
  c_schema.format = (large ? "Z" : "z").to_unsafe.as(LibC::Char*)
  begin
    CData.import_array(pointerof(array), pointerof(c_schema), pool, move: move).as(Arrow::BinaryViewArray)
  ensure
    CData.release_schema(pointerof(c_schema))
    CData.release_array(pointerof(array))
  end
end

private ALIVE = Set(Void*).new

# Threads unknown to Crystal can only read a stream with the help of execution contexts.
private FOREIGN_PULLS = {{ Fiber.has_constant?(:ExecutionContext) }}

# Without them, the consumer gets an error that says so, and may still release the stream.
private def expect_refusals(pulls : Array(ForeignPull), batch : Arrow::RecordBatch, pool : Arrow::MemoryPool) : Nil
  pulls.each do |pull|
    pull.failed_with.to_s.should start_with("Crystal ArrowArrayStream cannot be read from a thread unknown")
    pull.batches.should eq(0)
  end
  batch.release
  expect_clean(pool)
end

describe "Arrow::CDataInterface interop" do
  it "imports struct arrays whose children are longer than the struct" do
    pool = Arrow::MemoryPool.new
    struct_col = Arrow::StructArray.new(["a"], [int_column([1_i64, nil, 3_i64, 4_i64] of Int64?, pool)] of Arrow::ColumnArray, 4)
    batch = one_column_batch("s", struct_col)
    result = reimport(batch, pool) do |_, c_array|
      c_array.value.length = 2
      c_array.value.children[0].value.length = 2
    end
    result[0].as(Arrow::StructArray).child(0).as(Arrow::Int64Array).to_a.should eq([1_i64, nil])
    result.release
    batch.release
    expect_clean(pool)
  end

  it "exports zero-length slices with offset 0" do
    pool = Arrow::MemoryPool.new
    column = Arrow::Utf8ViewArray.from_nullable(["a", nil, "c"], pool: pool)
    empty = column.slice(2, 0)
    c_array = CData.export_array(empty, pool)
    c_array.offset.should eq(0)
    CData.release_array(pointerof(c_array))
    empty.release
    column.release
    expect_clean(pool)
  end

  it "exports dictionary keys in the index type the schema declares" do
    pool = Arrow::MemoryPool.new
    values = Arrow::Utf8ViewArray.from_values(Array.new(200, &.to_s), pool: pool)
    [Arrow::DataType.int8, Arrow::DataType.uint16, Arrow::DataType.int64].each do |index_type|
      type = Arrow::DataType.dictionary(index_type, Arrow::DataType.utf8_view)
      keys = Arrow::Int32Array.from_nullable([9, 101, nil, 7, 100, nil], pool: pool)
      whole = Arrow::DictionaryArray.new(keys, values.retain, data_type: type)
      batch = one_column_batch("d", whole.slice(1, 5))
      whole.release
      result = reimport(batch, pool) do |_, c_array|
        # A copied buffer list hides the array's origin, so it is read as foreign memory.
        column = c_array.value.children[0]
        column.value.buffers = Slice[column.value.buffers[0], column.value.buffers[1]].to_unsafe
      end
      dict = result[0].as(Arrow::DictionaryArray)
      Array.new(5) { |i| dict.null?(i) ? nil : dict.value_string_at(i) }.should eq(["101", nil, "7", "100", nil])
      result.release
      batch.release
    end

    type = Arrow::DataType.dictionary(Arrow::DataType.int8, Arrow::DataType.utf8_view)
    too_big = Arrow::DictionaryArray.new(Arrow::Int32Array.from_values([150], pool: pool), values, data_type: type)
    expect_raises(Arrow::CastError) { CData.export_array(too_big, pool) }
    too_big.release
    expect_clean(pool)
  end

  it "rejects list offsets that are negative, decreasing, or past the child" do
    pool = Arrow::MemoryPool.new
    offsets = Arrow::AlignedBuffer.allocate(12, pool: pool)
    [0, 1, 3].each_with_index { |v, i| offsets.as_ptr(Int32)[i] = v }
    batch = one_column_batch("l", Arrow::ListArray.new(offsets, int_column([1_i64, 2_i64, 3_i64] of Int64?, pool), 2))
    [[0, 1, 4], [0, 4, 3], [-1, 1, 3]].each do |bad|
      expect_raises(Arrow::SchemaError, /offsets/) do
        reimport(batch, pool) do |_, c_array|
          c_array.value.children[0].value.buffers = Slice[Pointer(Void).null, bad.to_unsafe.as(Void*)].to_unsafe
        end
      end
    end
    batch.release
    expect_clean(pool)
  end

  it "imports LargeList arrays" do
    pool = Arrow::MemoryPool.new
    offsets = Arrow::AlignedBuffer.allocate(12, pool: pool)
    [0, 1, 3].each_with_index { |v, i| offsets.as_ptr(Int32)[i] = v }
    batch = one_column_batch("l", Arrow::ListArray.new(offsets, int_column([1_i64, 2_i64, 3_i64] of Int64?, pool), 2))
    wide = [0_i64, 1_i64, 3_i64]
    result = reimport(batch, pool) do |c_schema, c_array|
      c_schema.value.children[0].value.format = "+L".to_unsafe.as(LibC::Char*)
      c_array.value.children[0].value.buffers = Slice[Pointer(Void).null, wide.to_unsafe.as(Void*)].to_unsafe
    end
    list = result[0].as(Arrow::ListArray)
    list.data_type.should eq(Arrow::DataType.list(Arrow::DataType.int64))
    {list.offsets_ptr[1], list.offsets_ptr[2]}.should eq({1, 3})
    result.release
    batch.release
    expect_clean(pool)
  end

  it "refuses batches with row-level nulls instead of dropping them" do
    pool = Arrow::MemoryPool.new
    batch = one_column_batch("a", int_column([1_i64, 2_i64, 3_i64] of Int64?, pool))
    bits = 0b101_u8
    {1_i64, -1_i64}.each do |null_count|
      expect_raises(Arrow::SchemaError, /null/) do
        reimport(batch, pool) do |_, c_array|
          c_array.value.buffers[0] = pointerof(bits).as(Void*)
          c_array.value.null_count = null_count
        end
      end
    end
    all_valid = 0b111_u8
    reimport(batch, pool) do |_, c_array|
      c_array.value.buffers[0] = pointerof(all_valid).as(Void*)
      c_array.value.null_count = -1
    end.release
    batch.release
    expect_clean(pool)
  end

  it "keeps a child schema that was moved out valid after its parent is released" do
    schema = Arrow::Schema.new([
      Arrow::Field.new("kept_child_name", Arrow::DataType.int64),
      Arrow::Field.new("other", Arrow::DataType.int32),
    ])
    parent = CData.export_schema(schema)
    source = parent.children[0]
    moved = source.value
    source.value.release = Proc(Pointer(CABI::ArrowSchema), Void).new(Pointer(Void).null, Pointer(Void).null)
    CData.release_schema(pointerof(parent))

    # Recycle the freed memory, if it was freed.
    blocks = Array.new(64) { LibC.malloc(172).tap { |block| block.as(UInt8*).clear(172) } }
    String.new(moved.name).should eq("kept_child_name")
    blocks.each { |block| LibC.free(block) }

    CData.release_schema(pointerof(moved))
    moved.release.pointer.null?.should be_true
    CData.live_export_pins.should eq(0)
  end

  it "accepts release callbacks from threads unknown to Crystal" do
    pool = Arrow::MemoryPool.new
    batch = one_column_batch("a", int_column([1_i64, nil, 3_i64] of Int64?, pool))
    50.times do
      c_schema, c_array = CData.export_batch(batch, pool)
      c_stream = CData.export_stream(batch.schema, [batch], pool)
      ForeignRelease.new(pointerof(c_array), pointerof(c_schema), pointerof(c_stream)).run
      c_array.release.pointer.null?.should be_true
      c_schema.release.pointer.null?.should be_true
      c_stream.release.pointer.null?.should be_true
    end
    batch.release
    expect_clean(pool)
  end

  it "answers a stream pulled from threads unknown to Crystal" do
    pool = Arrow::MemoryPool.new
    batch = one_column_batch("a", int_column((0_i64...3000_i64).map { |i| i.as(Int64?) }.to_a, pool))
    made = Atomic(Int32).new(0)
    pulls = Array.new(6) do |index|
      left = 5 + index
      # Allocates, raises and catches, which only a thread the GC knows can do.
      producer = -> do
        made.add(1)
        text = Array.new(100) { |i| i.to_s }.join
        begin
          raise text
        rescue
        end
        (left -= 1) >= 0 ? batch.retain.as(Arrow::RecordBatch?) : nil
      end
      ForeignPull.new(CData.export_stream(batch.schema, producer, pool))
    end
    pulls.each(&.start)
    pulls.each(&.join)
    next expect_refusals(pulls, batch, pool) unless FOREIGN_PULLS
    pulls.each_with_index do |pull, index|
      pull.failed_with.should be_nil
      pull.columns.should eq(1)
      pull.batches.should eq(5 + index)
      pull.sum.should eq((5 + index) * 2999_i64 * 1500)
    end
    made.get.should eq(6 * 6 + 15)
    batch.release
    expect_clean(pool)
  end

  it "reports a producer's error to a thread unknown to Crystal" do
    pool = Arrow::MemoryPool.new
    batch = one_column_batch("a", int_column([1_i64] of Int64?, pool))
    count = 0
    producer = -> do
      raise "the producer gave up" if (count += 1) > 2
      batch.retain.as(Arrow::RecordBatch?)
    end
    pull = ForeignPull.new(CData.export_stream(batch.schema, producer, pool))
    pull.start
    pull.join
    next expect_refusals([pull], batch, pool) unless FOREIGN_PULLS
    pull.batches.should eq(2)
    pull.failed_with.should eq("the producer gave up")
    batch.release
    expect_clean(pool)
  end

  it "answers a stream whose producer waits for unknown threads pulling other streams" do
    pool = Arrow::MemoryPool.new
    batch = one_column_batch("a", int_column([7_i64] of Int64?, pool))
    depth = 0
    producer = uninitialized Proc(Arrow::RecordBatch?)
    producer = -> do
      return nil.as(Arrow::RecordBatch?) if (depth += 1) > 12
      inner = ForeignPull.new(CData.export_stream(batch.schema, producer, pool))
      inner.start
      inner.join
      raise "inner stream failed: #{inner.failed_with}" if inner.failed_with
      batch.retain.as(Arrow::RecordBatch?)
    end
    pull = ForeignPull.new(CData.export_stream(batch.schema, producer, pool))
    pull.start
    pull.join
    next expect_refusals([pull], batch, pool) unless FOREIGN_PULLS
    pull.failed_with.should be_nil
    batch.release
    expect_clean(pool)
  end

  it "runs fibers of a producer while the pulling C function blocks this thread" do
    pool = Arrow::MemoryPool.new
    batch = one_column_batch("a", int_column([7_i64] of Int64?, pool))
    left = 3
    producer = -> do
      result = Channel(Arrow::RecordBatch?).new
      spawn { result.send((left -= 1) >= 0 ? batch.retain : nil) }
      result.receive.as(Arrow::RecordBatch?)
    end
    pull = ForeignPull.new(CData.export_stream(batch.schema, producer, pool))
    pull.start
    pull.join
    next expect_refusals([pull], batch, pool) unless FOREIGN_PULLS
    pull.failed_with.should be_nil
    pull.batches.should eq(3)
    batch.release
    expect_clean(pool)
  end

  it "borrows the memory of a moved array until everything imported from it is released" do
    pool = Arrow::MemoryPool.new
    producer = ForeignProducer.new
    batch = producer.import(pool, move: true)
    producer.releases.should eq(0)
    pool.used_bytes.should be < 20_000 # The views of the string column.

    values = batch["i"].as(Arrow::Int64Array)
    values.values.data_ptr.address.should eq(producer.values.to_unsafe.address)
    values.raw_value(999).should eq(999)
    part = values.slice(990, 10)
    strings = batch["s"].as(Arrow::Utf8ViewArray).slice(5, 2)
    batch.release
    producer.releases.should eq(0)
    part.as(Arrow::Int64Array).raw_value(9).should eq(999)
    part.release
    producer.releases.should eq(0)
    strings.as(Arrow::Utf8ViewArray)[0].should eq("a value of thirty bytes: 00005")
    strings.release
    producer.releases.should eq(1)
    expect_clean(pool)
  end

  it "keeps a moved array exported again alive" do
    pool = Arrow::MemoryPool.new
    producer = ForeignProducer.new
    batch = producer.import(pool, move: true)
    c_schema, c_array = CData.export_batch(batch, pool)
    batch.release
    producer.releases.should eq(0)
    c_array.children[0].value.buffers[1].address.should eq(producer.values.to_unsafe.address)
    CData.release_array(pointerof(c_array))
    CData.release_schema(pointerof(c_schema))
    producer.releases.should eq(1)
    expect_clean(pool)
  end

  it "releases a moved array once when its import fails, and leaves an unmoved one alone" do
    pool = Arrow::MemoryPool.new
    producer = ForeignProducer.new
    producer.offsets[500] = -1
    expect_raises(Arrow::SchemaError, /offsets/) { producer.import(pool, move: true) }
    producer.releases.should eq(1)
    expect_raises(Arrow::SchemaError, /released/) { producer.import(pool, move: true) }

    producer = ForeignProducer.new
    batch = producer.import(pool, move: false)
    producer.releases.should eq(0)
    batch["i"].as(Arrow::Int64Array).values.data_ptr.address.should_not eq(producer.values.to_unsafe.address)
    batch["s"].as(Arrow::Utf8ViewArray)[999].should eq("a value of thirty bytes: 00999")
    batch.release
    producer.releases.should eq(0)
    producer.release
    producer.releases.should eq(1)
    expect_clean(pool)
  end

  # Which objects a collection finds is up to the GC, so this calls the finalizers itself.
  it "releases a moved array that was only garbage collected" do
    pool = Arrow::MemoryPool.new
    producer = ForeignProducer.new
    batch = producer.import(pool, move: true)
    borrowed = [batch["i"].as(Arrow::Int64Array).values, batch["s"].as(Arrow::Utf8ViewArray).data_buffers[0]].map(&.allocation)
    borrowed.map(&.pointer.address).should eq([producer.values.to_unsafe.address, producer.text.to_unsafe.address])

    borrowed[0].finalize
    CData.live_export_pins
    producer.releases.should eq(0)
    # The last one only queues the release, because a finalizer may not call the producer.
    borrowed[1].finalize
    producer.releases.should eq(0)
    borrowed.each(&.finalize)
    CData.live_export_pins
    producer.releases.should eq(1)
    CData.live_export_pins
    producer.releases.should eq(1)
  end

  it "imports offsets into views for every length, null and alignment" do
    pool = Arrow::MemoryPool.new
    random = Random.new(5)
    {20, 700, 1600}.each do |count|
      {0..0, 0..12, 13..40, 0..40, 11..14}.each do |sizes|
        [false, true].each do |large|
          values = Array.new(count) { Bytes.new(random.rand(sizes)) { random.rand(1_u8..255_u8) } }
          valid = Array.new(count) { random.rand(5) > 0 }
          [nil, valid].each do |mask|
            [false, true].each do |move|
              result = import_binary(values, mask, large, random.rand(3), pool, move)
              values.each_with_index do |value, i|
                expected = mask && !mask[i] ? nil : value
                (result.null?(i) ? nil : result[i]).should eq(expected)
              end
              # Padding matters: equality compares whole views.
              copy = Arrow::BinaryViewArray.from_nullable(values.map_with_index { |value, i| mask && !mask[i] ? nil : value }, pool: pool)
              inline = values.count { |value| value.size <= 12 }
              mine, theirs = result.views.as_ptr(UInt128), copy.views.as_ptr(UInt128)
              same = (0...count).count { |i| (values[i].size <= 12 || (mask && !mask[i])) && mine[i] == theirs[i] }
              same.should be >= inline
              copy.release
              result.release
            end
          end
        end
      end
    end
    expect_clean(pool)
  end

  it "rejects dictionary keys outside the dictionary unless their row is null" do
    pool = Arrow::MemoryPool.new
    other = Arrow::MemoryPool.new # Forces a real import.
    dictionary = Arrow::Utf8ViewArray.from_values(["x", "y"], pool: pool)
    {[0, 1, 2], [0, -1, 1]}.each do |keys|
      column = Arrow::DictionaryArray.new(Arrow::Int32Array.from_values(keys, pool: pool), dictionary.retain)
      c_array = CData.export_array(column)
      expect_raises(Arrow::SchemaError, /out of bounds/) { CData.import_array(pointerof(c_array), column.data_type, other) }

      bits = 0b111_u8 & ~(1_u8 << keys.index! { |key| !(0 <= key < 2) })
      c_array.buffers[0] = pointerof(bits).as(Void*)
      c_array.null_count = 1
      imported = CData.import_array(pointerof(c_array), column.data_type, other).as(Arrow::DictionaryArray)
      imported.null_count.should eq(1)
      3.times { |i| (0..1).should contain(imported.keys.raw_value(i)) }
      imported.release
      CData.release_array(pointerof(c_array))
      column.release
    end
    dictionary.release
    expect_clean(other)
    expect_clean(pool)
  end

  it "forgets the wire layout of a stream released through its own callback" do
    pool = Arrow::MemoryPool.new
    batch = one_column_batch("s", Arrow::Utf8ViewArray.from_values(["a string longer than twelve bytes"], pool: pool))
    get_schema = ->(_stream : CABI::ArrowArrayStream*, target : CABI::ArrowSchema*) do
      target.value = CData.export_schema(Arrow::Schema.new([Arrow::Field.new("s", Arrow::DataType.utf8_view)]))
      target.value.children[0].value.format = "u".to_unsafe.as(LibC::Char*)
      0
    end
    c_stream = CData.export_stream(batch.schema, [batch], pool)
    real_get_schema = c_stream.get_schema
    c_stream.get_schema = get_schema
    CData.import_stream_schema(pointerof(c_stream)) # Remembers 32-bit offsets for this address.
    c_stream.get_schema = real_get_schema
    CData.import_stream_schema(pointerof(c_stream))
    # Another pool forces a copy, so the declared layout matters.
    other = Arrow::MemoryPool.new
    result = CData.import_stream_next(pointerof(c_stream), batch.schema, other).not_nil!
    result["s"].as(Arrow::Utf8ViewArray)[0].should eq("a string longer than twelve bytes")
    result.release
    CData.release_stream(pointerof(c_stream))
    batch.release
    expect_clean(pool)
  end
end
