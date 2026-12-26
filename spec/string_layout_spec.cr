require "./spec_helper"

private alias CData = Arrow::CDataInterface
private alias DT = Arrow::DataType
private alias Layout = Arrow::CDataInterface::StringLayout

private LONG = "a string beyond the inline size"

private TEXTS = ["", "twelve bytes", nil, LONG, "é", nil, "#{LONG}!", "z"] of String?

private def texts(pool : Arrow::MemoryPool, rows : Range(Int32, Int32) = 0..7) : Arrow::Utf8ViewArray
  Arrow::Utf8ViewArray.from_nullable(TEXTS[rows], pool: pool)
end

private def format_of(schema : Arrow::ArrowCABI::ArrowSchema) : String
  String.new(schema.format)
end

describe "Arrow::CDataInterface::StringLayout" do
  it "writes offsets and values the way Utf8 and LargeUtf8 have them" do
    with_checked_pool do |pool|
      whole = texts(pool)
      column = whole.slice(1, 6)
      { {Layout::Offsets, "u", Int32}, {Layout::LargeOffsets, "U", Int64} }.each do |layout, format, type|
        c_schema = CData.export_field(Arrow::Field.new("s", DT.utf8), strings: layout)
        c_array = CData.export_array(column, pool, strings: layout)
        format_of(c_schema).should eq(format)
        c_array.n_buffers.should eq(3)
        c_array.offset.should eq(0)
        c_array.null_count.should eq(2)
        (c_array.buffers[0].as(Pointer(UInt8)).value & 0x3f).should eq(0b101101)
        offsets = type == Int32 ? c_array.buffers[1].as(Pointer(Int32)).to_slice(7).map(&.to_i64) : c_array.buffers[1].as(Pointer(Int64)).to_slice(7)
        offsets.to_a.should eq([0, 12, 12, 43, 45, 45, 77])
        String.new(c_array.buffers[2].as(Pointer(UInt8)), 77).should eq("twelve bytes#{LONG}é#{LONG}!")

        other = Arrow::MemoryPool.new
        back = CData.import_array(pointerof(c_array), pointerof(c_schema), other)
        back.as(Arrow::Utf8ViewArray).to_a.should eq(column.to_a)
        back.release
        other.used_bytes.should eq(0)
        CData.release_array(pointerof(c_array))
        CData.release_schema(pointerof(c_schema))
      end
      column.release
      whole.release
    end
  end

  it "reaches values below lists, structs, dictionaries, runs and constants" do
    with_checked_pool do |pool|
      binary = Arrow::BinaryViewArray.from_nullable([nil, LONG.to_slice], pool: pool)
      list = Arrow::FixedSizeListArray.new(texts(pool), 4, 2)
      words = texts(pool, 0..1)
      dictionary = Arrow::DictionaryArray.encode(words, pool: pool)
      words.release
      runs = Arrow::RunEndEncodedArray.new(Arrow::Int32Array.from_values([1, 2], pool: pool), texts(pool, 2..3), 2)
      struct_array = Arrow::StructArray.new(["b"], [binary] of Arrow::ColumnArray, 2)
      constant = Arrow::ConstantArray.new(texts(pool, 3..3), 2)
      columns = [list, dictionary, runs, struct_array, constant] of Arrow::ColumnArray
      schema = Arrow::Schema.new(columns.map_with_index { |column, i| Arrow::Field.new("c#{i}", column.data_type) })
      batch = Arrow::RecordBatch.new(schema, columns, 2)

      c_schema, c_array = CData.export_batch(batch, pool, strings: :offsets)
      format_of(c_schema.children[0].value.children[0].value).should eq("u")
      format_of(c_schema.children[1].value.dictionary.value).should eq("u")
      format_of(c_schema.children[2].value.children[1].value).should eq("u")
      format_of(c_schema.children[3].value.children[0].value).should eq("z")
      format_of(c_schema.children[4].value).should eq("u")
      CData.release_array(pointerof(c_array))
      CData.release_schema(pointerof(c_schema))

      stream = CData.export_stream(schema, [batch, batch], pool, strings: Layout::LargeOffsets)
      other = Arrow::MemoryPool.new
      _, batches = CData.import_stream(pointerof(stream), other)
      batches.size.should eq(2)
      batches.each do |copy|
        schema.size.times { |i| copy[i].value_equal?(batch[i]).should be_true }
        copy.release
      end
      CData.release_stream(pointerof(stream))
      other.used_bytes.should eq(0)
      batch.release
    end
    CData.live_export_pins.should eq(0)
  end

  it "raises for more values than 32-bit offsets can address, and for views outside their buffers" do
    with_checked_pool do |pool|
      data = Arrow::AlignedBuffer.allocate(1 << 20, pool: pool)
      views = Arrow::AlignedBuffer.allocate(2048 * 16, pool: pool)
      2048.times { |i| views.as_ptr(Arrow::StringView)[i] = Arrow::StringView.new(1 << 20, 0_u32, 0, 0) }
      column = Arrow::BinaryViewArray.new(views, [data], 2048, nil)
      expect_raises(OverflowError, "LargeOffsets") { CData.export_array(column, pool, strings: :offsets) }

      few = column.slice(0, 2)
      views.as_ptr(Arrow::StringView)[1] = Arrow::StringView.new(1 << 20, 0_u32, 0, 1)
      expect_raises(Arrow::ValidationError, "row 1") { CData.export_array(few, pool, strings: :offsets) }
      views.as_ptr(Arrow::StringView)[1] = Arrow::StringView.new(1 << 20, 0_u32, 3, 0)
      expect_raises(Arrow::ValidationError, "row 1") { CData.export_array(few, pool, strings: :large_offsets) }
      few.release
      column.release
    end
    CData.live_export_pins.should eq(0)
  end

  it "keeps to the memory limit of the pool" do
    source = Arrow::MemoryPool.new
    column = texts(source)
    with_checked_pool(limit_bytes: 64_i64) do |pool|
      expect_raises(Arrow::MemoryLimitError) { CData.export_array(column, pool, strings: :offsets) }
    end
    column.release
    source.used_bytes.should eq(0)
  end
end
