require "./spec_helper"
require "./support/sample_arrays"

private alias CABI = Arrow::ArrowCABI
private alias CData = Arrow::CDataInterface
private alias DT = Arrow::DataType

private def expect_clean(*pools : Arrow::MemoryPool) : Nil
  CData.live_export_pins.should eq(0)
  pools.each do |pool|
    pool.trim_cache
    pool.used_bytes.should eq(0)
  end
end

# Exports `array`, lets the block tamper with the C array, and imports it into another pool,
# so that the import really reads the C structs.
private def pass_through(array : Arrow::ColumnArray, target : Arrow::MemoryPool, *, move : Bool = false, format : String? = nil, & : Pointer(CABI::ArrowArray) ->) : Arrow::ColumnArray
  c_schema = CData.export_field(Arrow::Field.new("c", array.data_type))
  c_array = CData.export_array(array)
  c_schema.format = format.to_unsafe.as(LibC::Char*) if format
  begin
    yield pointerof(c_array)
    CData.import_array(pointerof(c_array), pointerof(c_schema), target, move: move)
  ensure
    CData.release_schema(pointerof(c_schema))
    CData.release_array(pointerof(c_array))
  end
end

private def pass_through(array : Arrow::ColumnArray, target : Arrow::MemoryPool, **options) : Arrow::ColumnArray
  pass_through(array, target, **options) { }
end

describe "Arrow::CDataInterface with every Arrow type" do
  it "writes and reads the format strings" do
    {
      "e"           => DT.float16,
      "tdm"         => DT.date64,
      "tts"         => DT.time32(Arrow::TimeUnit::Second),
      "ttm"         => DT.time32(Arrow::TimeUnit::Millisecond),
      "ttu"         => DT.time64(Arrow::TimeUnit::Microsecond),
      "ttn"         => DT.time64(Arrow::TimeUnit::Nanosecond),
      "d:7,2,32"    => DT.decimal32(7, 2),
      "d:18,-3,64"  => DT.decimal64(18, -3),
      "d:20,5"      => DT.decimal128(20, 5),
      "d:76,10,256" => DT.decimal256(76, 10),
      "w:0"         => DT.fixed_size_binary(0),
      "w:42"        => DT.fixed_size_binary(42),
    }.each do |format, type|
      CData.format_for(type).should eq(format)
      CData.data_type_from_format(format).should eq(type)
    end
    CData.data_type_from_format("d:20,5,128").should eq(DT.decimal128(20, 5))

    field = Arrow::Field.new("x", DT.int64)
    CData.format_for(DT.list_view(field)).should eq("+vl")
    CData.format_for(DT.fixed_size_list(field, 3)).should eq("+w:3")
    CData.format_for(DT.union([field], Arrow::UnionMode::Dense, [9_i8])).should eq("+ud:9")
    CData.format_for(DT.union([field, field])).should eq("+us:0,1")
    CData.format_for(DT.union([] of Arrow::Field)).should eq("+us:")
    CData.format_for(DT.run_end_encoded(DT.utf8_view)).should eq("+r")

    ["w:", "w:-1", "w:x", "ttx", "tt", "d:0,0", "d:10,0,32", "d:5", "d:5,1,16", "d:5,1,32,1", "d:x,1", "+w:3", "+q"].each do |format|
      expect_raises(Arrow::Error) { CData.data_type_from_format(format) }
    end
  end

  it "round-trips every array, slice, and field attribute, copying and borrowing" do
    pool = Arrow::MemoryPool.new
    target = Arrow::MemoryPool.new
    SampleArrays.all(pool).each do |array|
      { {0, 6}, {1, 5}, {2, 3}, {5, 1}, {6, 0} }.each do |(offset, length)|
        slice = array.slice(offset, length)
        {false, true}.each do |move|
          result = pass_through(slice, target, move: move)
          result.data_type.equals_with_metadata?(array.data_type).should be_true
          result.value_equal?(slice).should be_true
          result.validate!(values: false)
          result.release
        end
        slice.release
      end
      array.release
    end
    expect_clean(pool, target)
  end

  it "round-trips batches and streams of them" do
    pool = Arrow::MemoryPool.new
    target = Arrow::MemoryPool.new
    columns = SampleArrays.all(pool)
    fields = columns.map_with_index { |column, i| Arrow::Field.new("c#{i}", column.data_type, metadata: {"ARROW:extension:name" => "e#{i}"}) }
    batch = Arrow::RecordBatch.new(Arrow::Schema.new(fields), columns)
    tail = batch.slice(2, 4)
    stream = CData.export_stream(batch.schema, [batch, tail], pool)
    schema, batches = CData.import_stream(pointerof(stream), target)
    schema.equals_with_metadata?(batch.schema).should be_true
    batches[0].value_equal?(batch).should be_true
    batches[1].value_equal?(tail).should be_true
    CData.release_stream(pointerof(stream))
    batches.each(&.release)
    tail.release
    batch.release
    expect_clean(pool, target)
  end

  it "keeps nullability, names, and metadata of all children in the C schema" do
    type = SampleArrays.element(DT.int64)
    {
      DT.list(type), DT.list_view(type), DT.fixed_size_list(type, 2), DT.struct_type([type]), DT.union([type]),
    }.each do |parent|
      c_schema = CData.export_field(Arrow::Field.new("p", parent))
      child = c_schema.children[0].value
      String.new(child.name).should eq("élément")
      child.flags.should eq(0)
      CData.decode_metadata(child.metadata).should eq(type.metadata)
      CData.import_field(pointerof(c_schema)).data_type.equals_with_metadata?(parent).should be_true
      CData.release_schema(pointerof(c_schema))
    end

    map = DT.map(Arrow::Field.new("k", DT.int32, nullable: false), type, keys_sorted: true)
    c_schema = CData.export_field(Arrow::Field.new("m", map))
    entries = c_schema.children[0].value
    {String.new(entries.name), entries.flags, entries.children[1].value.flags}.should eq({"entries", 0, 0})
    CData.import_field(pointerof(c_schema)).data_type.equals_with_metadata?(map).should be_true
    CData.release_schema(pointerof(c_schema))
    CData.live_export_pins.should eq(0)
  end

  it "shares memory both ways" do
    pool = Arrow::MemoryPool.new
    target = Arrow::MemoryPool.new
    rows = 5000
    type_ids = Arrow::AlignedBuffer.allocate(rows.to_i64, pool: pool, zero: true)
    offsets = Arrow::AlignedBuffer.allocate(rows.to_i64 * 4, pool: pool)
    rows.times { |i| offsets.as_ptr(Int32)[i] = rows - 1 - i }
    values = Arrow::FixedSizeBinaryArray.from_values(Array.new(rows) { |i| i.to_s.rjust(8, '0').to_slice }, 8, pool: pool)
    type = DT.union([Arrow::Field.new("m", values.data_type)], Arrow::UnionMode::Dense)
    union = Arrow::UnionArray.new(type_ids, [values] of Arrow::ColumnArray, rows, type, offsets)

    result = pass_through(union, target, move: true).as(Arrow::UnionArray)
    result.value_equal?(union).should be_true
    result.type_ids.data_ptr.should eq(type_ids.data_ptr)
    result.offsets.not_nil!.data_ptr.should eq(offsets.data_ptr)
    result.children[0].as(Arrow::FixedSizeBinaryArray).values.data_ptr.should eq(values.values.data_ptr)
    target.used_bytes.should eq(0)
    union.release
    result.children[0].as(Arrow::FixedSizeBinaryArray).raw_bytes(4999).should eq("00004999".to_slice)
    result.release
    expect_clean(pool, target)
  end

  it "imports list views with 64-bit offsets" do
    pool = Arrow::MemoryPool.new
    target = Arrow::MemoryPool.new
    source = SampleArrays.list_view(pool)
    offsets = Slice.new(6) { |i| source.offsets_ptr[i].to_i64 }
    sizes = Slice.new(6) { |i| source.sizes_ptr[i].to_i64 }
    wide = {offsets, sizes}
    result = pass_through(source, target, format: "+vL") do |c_array|
      2.times { |i| c_array.value.buffers[1 + i] = wide[i].to_unsafe.as(Void*) }
    end
    result.value_equal?(source).should be_true
    result.release

    offsets[0] = 1_i64 << 32
    expect_raises(Arrow::ValidationError) do
      pass_through(source, target, format: "+vL") do |c_array|
        2.times { |i| c_array.value.buffers[1 + i] = wide[i].to_unsafe.as(Void*) }
      end
    end
    source.release
    expect_clean(pool, target)
  end

  it "rejects arrays that refer outside their children" do
    pool = Arrow::MemoryPool.new
    target = Arrow::MemoryPool.new
    views = SampleArrays.list_view(pool)
    dense = SampleArrays.union(pool, Arrow::UnionMode::Dense)
    runs = SampleArrays.run_end_encoded(pool)
    lists = SampleArrays.fixed_size_list(pool)
    bad_ints = Slice[3, 0, 0, 0, 9, 0]
    bad_ids = Slice[7_i8, 3_i8, 3_i8, 7_i8, 4_i8, 3_i8]
    bad_ends = Slice[2_i16, 2_i16, 6_i16]
    {false, true}.each do |move|
      expect_raises(Arrow::ValidationError) do
        pass_through(views, target, move: move) { |c| c.value.buffers[1] = bad_ints.to_unsafe.as(Void*) }
      end
      expect_raises(Arrow::ValidationError) do
        pass_through(dense, target, move: move) { |c| c.value.buffers[1] = bad_ints.to_unsafe.as(Void*) }
      end
      expect_raises(Arrow::ValidationError) do
        pass_through(dense, target, move: move) { |c| c.value.buffers[0] = bad_ids.to_unsafe.as(Void*) }
      end
      expect_raises(Arrow::ValidationError) do
        pass_through(runs, target, move: move) { |c| c.value.children[0].value.buffers[1] = bad_ends.to_unsafe.as(Void*) }
      end
      expect_raises(Arrow::ValidationError) do
        pass_through(runs, target, move: move) { |c| c.value.length = 7 }
      end
      expect_raises(Arrow::SchemaError, "length (12) < offset + length (14)") do
        pass_through(lists, target, move: move) do |c|
          c.value.length = 7
          c.value.buffers[0] = Pointer(Void).null
          c.value.null_count = 0
        end
      end
      expect_raises(Arrow::SchemaError, "must have 2 children") do
        pass_through(dense, target, move: move) { |c| c.value.n_children = 1 }
      end
    end
    [views, dense, runs, lists].each(&.release)
    expect_clean(pool, target)
  end

  it "rejects malformed schemas of nested types" do
    c_schema = CData.export_field(Arrow::Field.new("u", DT.union([Arrow::Field.new("a", DT.int64), Arrow::Field.new("b", DT.int64)])))
    ["+us:0", "+us:0,0", "+us:0,-1", "+us:0,128", "+us:0,x", "+w:2", "+w:x", "+w:-1", "+vl", "+m", "+x"].each do |format|
      copy = c_schema
      copy.format = format.to_unsafe.as(LibC::Char*)
      expect_raises(Arrow::Error) { CData.import_field(pointerof(copy)) }
    end
    # Run ends cannot be strings.
    copy = c_schema
    copy.format = "+r".to_unsafe.as(LibC::Char*)
    copy.children[0].value.format = "u".to_unsafe.as(LibC::Char*)
    expect_raises(Arrow::Error) { CData.import_field(pointerof(copy)) }
    CData.release_schema(pointerof(c_schema))
    CData.live_export_pins.should eq(0)
  end

  it "rejects views whose unused bytes or prefix would break comparing them as words" do
    pool = Arrow::MemoryPool.new
    target = Arrow::MemoryPool.new
    array = Arrow::Utf8ViewArray.from_values(["ab", "a string longer than twelve"], pool: pool)
    {4 + 3, 15, 16 + 4}.each do |position|
      views = Bytes.new(32)
      array.views.data_ptr.copy_to(views.to_unsafe, 32)
      views[position] ^= 1
      expect_raises(Arrow::SchemaError) do
        pass_through(array, target) { |c| c.value.buffers[1] = views.to_unsafe.as(Void*) }
      end
    end
    array.release
    expect_clean(pool, target)
  end

  it "finds a damaged view anywhere among long and short ones" do
    pool = Arrow::MemoryPool.new
    target = Arrow::MemoryPool.new
    rng = Random.new(5)
    {1, 511, 512, 513, 1300}.each do |count|
      {0.0, 0.5, 1.0}.each do |share|
        values = Array.new(count) { (rng.rand < share ? "a string longer than twelve " : "short ") + rng.rand(1000).to_s }
        array = Arrow::Utf8ViewArray.from_values(values, pool: pool)
        same = pass_through(array, target)
        same.value_equal?(array).should be_true
        same.release
        row = rng.rand(count)
        # Length, prefix or value, and offset or padding.
        {0, 7, 15}.each do |byte|
          views = array.views.to_slice[0, count * 16].dup
          views[row * 16 + (byte == 0 ? 3 : byte)] ^= 0x7f
          expect_raises(Arrow::Error, /view at index #{row} /) do
            pass_through(array, target) { |c| c.value.buffers[1] = views.to_unsafe.as(Void*) }
          end unless byte == 7 && values[row].bytesize <= 12
        end
        array.release
      end
    end
    expect_clean(pool, target)
  end

  it "accepts nulls below unions and runs that are declared not to be null" do
    pool = Arrow::MemoryPool.new
    target = Arrow::MemoryPool.new
    ints = -> { Arrow::Int32Array.from_nullable([1, nil, 3], pool: pool).as(Arrow::ColumnArray) }
    runs = Arrow::RunEndEncodedArrayBuilder.new(pool: pool)
    3.times { runs.append_run(1) }
    ids = Arrow::AlignedBuffer.from_bytes(Bytes.new(3), pool: pool)
    union = Arrow::UnionArray.new(ids, [ints.call], 3, DT.union([Arrow::Field.new("i", DT.int32)]))
    columns = [runs.finish(ints.call), union, ints.call] of Arrow::ColumnArray
    batch = Arrow::RecordBatch.new(Arrow::Schema.new(columns.map_with_index { |column, i| Arrow::Field.new("c#{i}", column.data_type) }), columns)
    import = ->(strict : Int32) do
      c_schema, c_array = CData.export_batch(batch, pool)
      begin
        strict.times { |i| c_schema.children[i].value.flags = 0_i64 }
        CData.import_batch(pointerof(c_schema), pointerof(c_array), target)
      ensure
        CData.release_schema(pointerof(c_schema))
        CData.release_array(pointerof(c_array))
      end
    end
    imported = import.call(2)
    imported.schema.fields.map(&.nullable?).should eq([false, false, true])
    imported.columns.zip(columns) { |a, b| a.value_equal?(b).should be_true }
    imported.release
    expect_raises(Arrow::SchemaError, /Non-nullable column "c2"/) { import.call(3) }
    batch.release
    expect_clean(pool, target)
  end

  it "does not read the offsets of empty lists, which may lie in an empty buffer" do
    pool = Arrow::MemoryPool.new
    target = Arrow::MemoryPool.new
    list = Arrow::ListArray.new(Arrow::AlignedBuffer.allocate(4, pool: pool, zero: true), Arrow.empty_array(DT.int64, pool), 0)
    unreadable = LibC.mmap(nil, 16384, LibC::PROT_NONE, LibC::MAP_PRIVATE | LibC::MAP_ANON, -1, 0)
    {false, true}.each do |move|
      result = pass_through(list, target, move: move) { |c| c.value.buffers[1] = unreadable }
      result.length.should eq(0)
      result.validate!
      result.release
    end
    LibC.munmap(unreadable, 16384)
    list.release
    expect_clean(pool, target)
  end

  it "borrows keys of 32 bits whether they are signed or not" do
    pool = Arrow::MemoryPool.new
    target = Arrow::MemoryPool.new
    keys = Arrow::Int32Array.from_nullable(Array.new(5000) { |i| i % 3 == 0 ? nil : i % 2 }, pool: pool)
    array = Arrow::DictionaryArray.new(keys, Arrow::Int64Array.from_values([10_i64, 20_i64], pool: pool))
    address = keys.values_ptr.address
    {"i", "I"}.each do |format|
      result = pass_through(array, target, move: true, format: format).as(Arrow::DictionaryArray)
      result.keys.values_ptr.address.should eq(address)
      result.value_equal?(array).should be_true
      result.release
    end
    array.release
    expect_clean(pool, target)
  end

  it "declares the index type of dictionaries it imports as Int32 throughout" do
    pool = Arrow::MemoryPool.new
    keys = Arrow::Int32Array.from_values([1, 0], pool: pool)
    values = Arrow::Int64Array.from_values([10_i64, 20_i64], pool: pool)
    column = Arrow::DictionaryArray.new(keys, values, nil, DT.dictionary(DT.int8, DT.int64))
    batch = Arrow::RecordBatch.new(Arrow::Schema.new([Arrow::Field.new("d", column.data_type)]), [column] of Arrow::ColumnArray)
    stream = CData.export_stream(batch.schema, [batch], pool)
    schema, batches = CData.import_stream(pointerof(stream), pool)
    schema[0].data_type.should eq(DT.dictionary(DT.int32, DT.int64))
    batches[0].schema.should eq(schema)
    batches[0].value_equal?(batch, ignore_labels: true).should be_false # The index types differ.
    batches[0][0].as(Arrow::DictionaryArray).values.value_equal?(values).should be_true
    CData.release_stream(pointerof(stream))
    batches.each(&.release)
    batch.release
    expect_clean(pool)
  end
end

describe "Arrow::CDataInterface without enough memory" do
  it "exports unions and runs without a bitmap that no consumer gets" do
    pool = Arrow::MemoryPool.new(limit_bytes: 1024_i64)
    ends = Arrow::Int32Array.from_values([600, 1200], pool: pool)
    runs = Arrow::RunEndEncodedArray.new(ends, Arrow::NullColumnArray.new(2), 1200)
    builder = Arrow::UnionArrayBuilder.new(DT.union([Arrow::Field.new("n", DT.null)], Arrow::UnionMode::Sparse), 400, pool)
    400.times { builder.append(0) }
    union = builder.finish([Arrow::NullColumnArray.new(400)] of Arrow::ColumnArray)
    room = 1024_i64 - pool.used_bytes
    pool.reserve(room)
    {runs, union}.each do |column|
      exported = CData.export_array(column)
      exported.null_count.should eq(0)
      CData.release_array(pointerof(exported))
      column.release
    end
    pool.unreserve(room)
    expect_clean(pool)
  end
end
