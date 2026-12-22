require "./spec_helper"

private class UnsupportedExportTestArray < Arrow::ColumnArray
  getter length : Int32

  def initialize(@length : Int32)
  end

  def data_type : Arrow::DataType
    Arrow::DataType.int64
  end

  def validity : Arrow::ValidityBitmap?
    nil
  end

  def slice(offset : Int32, len : Int32) : self
    self.class.new(len)
  end

  def retain : self
    self
  end

  def release : Nil
  end
end

describe Arrow::CDataInterface do
  it "exports zero-copy ArrowSchema & ArrowArray and roundtrips all core types with zero leaks" do
    with_checked_pool do |pool|
      schema = Arrow::Schema.new([
        Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("ts", Arrow::DataType.timestamp, nullable: false),
        Arrow::Field.new("score", Arrow::DataType.float64, nullable: true),
        Arrow::Field.new("active", Arrow::DataType.boolean, nullable: true),
        Arrow::Field.new("note", Arrow::DataType.utf8_view, nullable: true),
      ])

      ids = Arrow::Int64Array.from_values([1_i64, 2_i64, 3_i64], pool: pool)
      ts = Arrow::Int64Array.from_values([1000_i64, 2000_i64, 3000_i64], pool: pool, data_type: Arrow::DataType.timestamp)
      scores = Arrow::Float64Array.from_nullable([9.5, nil, 7.25], pool: pool)
      actives = Arrow::BooleanArray.from_nullable([true, false, nil], pool: pool)
      notes = Arrow::Utf8ViewArray.from_nullable(["short", nil, "long-out-of-line-utf8-view-payload"], pool: pool)

      orig_id_ptr = ids.values.data_ptr.address
      batch = Arrow::RecordBatch.new(schema, [ids, ts, scores, actives, notes] of Arrow::ColumnArray)

      c_schema, c_array = Arrow::CDataInterface.export_batch(batch, pool)

      # Verify true zero-copy: exported C ArrowArray buffer[1] points directly at Arrow's off-GC buffer!
      c_array.children[0].value.buffers[1].address.should eq(orig_id_ptr)
      String.new(c_schema.format).should eq("+s")
      String.new(c_schema.children[4].value.format).should eq("vu")

      # Release original batch BEFORE importing -> exported CDataInterface pin keeps buffers alive!
      batch.release

      imported = Arrow::CDataInterface.import_batch(pointerof(c_schema), pointerof(c_array), pool)
      imported.schema.should eq(schema)
      imported["id"].as(Arrow::Int64Array).to_a.should eq([1_i64, 2_i64, 3_i64])
      imported["ts"].as(Arrow::Int64Array).to_a.should eq([1000_i64, 2000_i64, 3000_i64])
      imported["score"].as(Arrow::Float64Array).to_a.should eq([9.5, nil, 7.25])
      imported["active"].as(Arrow::BooleanArray).to_a.should eq([true, false, nil])
      imported["note"].as(Arrow::Utf8ViewArray).to_a.should eq(["short", nil, "long-out-of-line-utf8-view-payload"])

      # Release C structs via Arrow C Data Interface callbacks & release imported batch
      Arrow::CDataInterface.release_array(pointerof(c_array))
      Arrow::CDataInterface.release_schema(pointerof(c_schema))
      Arrow::CDataInterface.live_export_pins.should eq(0)
      imported.release
    end
  end

  it "exports and imports sliced nullable PrimitiveArray without double-offsetting" do
    with_checked_pool do |pool|
      base_i64 = Arrow::Int64Array.from_nullable([10_i64, nil, 30_i64, 40_i64, nil, 60_i64, 70_i64], pool: pool)
      base_f64 = Arrow::Float64Array.from_nullable([nil, 1.5, 2.5, nil, 4.5, 5.5, 6.5], pool: pool)
      base_nonnull = Arrow::Int32Array.from_values([100_i32, 200_i32, 300_i32, 400_i32, 500_i32], pool: pool)

      # Slice starting at offset 2 (and double-slice to offset 3)
      sliced_i64 = base_i64.slice(2, 4)          # [30, 40, nil, 60]
      double_sliced_i64 = sliced_i64.slice(1, 3) # [40, nil, 60]
      sliced_f64 = base_f64.slice(1, 4)          # [1.5, 2.5, nil, 4.5]
      sliced_nonnull = base_nonnull.slice(2, 3)  # [300, 400, 500]

      base_i64_ptr = base_i64.values.allocation.pointer.address

      c_i64 = Arrow::CDataInterface.export_array(sliced_i64)
      c_i64_double = Arrow::CDataInterface.export_array(double_sliced_i64)
      c_f64 = Arrow::CDataInterface.export_array(sliced_f64)
      c_nonnull = Arrow::CDataInterface.export_array(sliced_nonnull)

      # Zero-copy unshifted base pointer + shared element offset (no double-offsetting!)
      c_i64.offset.should eq(2_i64)
      c_i64.buffers[1].address.should eq(base_i64_ptr)
      c_i64_double.offset.should eq(3_i64)
      c_i64_double.buffers[1].address.should eq(base_i64_ptr)
      c_nonnull.offset.should eq(0_i64)

      # Release all originals before import to verify pins keep backing memory live
      double_sliced_i64.release
      sliced_i64.release
      sliced_f64.release
      sliced_nonnull.release
      base_i64.release
      base_f64.release
      base_nonnull.release

      imp_i64 = Arrow::CDataInterface.import_array(pointerof(c_i64), Arrow::DataType.int64, pool)
      imp_i64_double = Arrow::CDataInterface.import_array(pointerof(c_i64_double), Arrow::DataType.int64, pool)
      imp_f64 = Arrow::CDataInterface.import_array(pointerof(c_f64), Arrow::DataType.float64, pool)
      imp_nonnull = Arrow::CDataInterface.import_array(pointerof(c_nonnull), Arrow::DataType.int32, pool)

      imp_i64.as(Arrow::Int64Array).to_a.should eq([30_i64, 40_i64, nil, 60_i64])
      imp_i64_double.as(Arrow::Int64Array).to_a.should eq([40_i64, nil, 60_i64])
      imp_f64.as(Arrow::Float64Array).to_a.should eq([1.5, 2.5, nil, 4.5])
      imp_nonnull.as(Arrow::Int32Array).to_a.should eq([300_i32, 400_i32, 500_i32])

      Arrow::CDataInterface.release_array(pointerof(c_i64))
      Arrow::CDataInterface.release_array(pointerof(c_i64_double))
      Arrow::CDataInterface.release_array(pointerof(c_f64))
      Arrow::CDataInterface.release_array(pointerof(c_nonnull))
      Arrow::CDataInterface.live_export_pins.should eq(0)

      imp_i64.release
      imp_i64_double.release
      imp_f64.release
      imp_nonnull.release
    end
  end

  it "exports and imports sliced nullable Utf8ViewArray, BooleanArray, and mismatched-offset PrimitiveArray" do
    with_checked_pool do |pool|
      strs = Arrow::Utf8ViewArray.from_nullable(
        ["a", nil, "inline-str", "very-long-out-of-line-payload-1", nil, "very-long-out-of-line-payload-2"],
        pool: pool
      )
      sliced_strs = strs.slice(2, 4) # ["inline-str", "very-long-out-of-line-payload-1", nil, "very-long-out-of-line-payload-2"]

      bools = Arrow::BooleanArray.from_nullable([true, nil, false, true, nil, false], pool: pool)
      sliced_bools = bools.slice(1, 4) # [nil, false, true, nil]

      # Manually constructed PrimitiveArray where validity has bit_offset=2 while values has byte_offset=0
      raw_vals = Arrow::AlignedBuffer.allocate(3 * sizeof(Int64), pool: pool, zero: false)
      raw_vals.as_ptr(Int64)[0] = 101_i64
      raw_vals.as_ptr(Int64)[1] = 202_i64
      raw_vals.as_ptr(Int64)[2] = 303_i64
      raw_bm = Arrow::ValidityBitmap.from_bools([true, true, false, true, false], pool: pool)
      mismatched_bm = raw_bm.slice(2, 3) # [false, true, false] with bit_offset=2
      raw_bm.release
      mismatched_arr = Arrow::Int64Array.new(raw_vals, 3, mismatched_bm)

      c_strs = Arrow::CDataInterface.export_array(sliced_strs)
      c_bools = Arrow::CDataInterface.export_array(sliced_bools)
      c_mismatched = Arrow::CDataInterface.export_array(mismatched_arr)
      c_mismatched.offset.should eq(0_i64)

      sliced_strs.release
      strs.release
      sliced_bools.release
      bools.release
      mismatched_arr.release

      imp_strs = Arrow::CDataInterface.import_array(pointerof(c_strs), Arrow::DataType.utf8_view, pool)
      imp_bools = Arrow::CDataInterface.import_array(pointerof(c_bools), Arrow::DataType.boolean, pool)
      imp_mismatched = Arrow::CDataInterface.import_array(pointerof(c_mismatched), Arrow::DataType.int64, pool)

      imp_strs.as(Arrow::Utf8ViewArray).to_a.should eq(
        ["inline-str", "very-long-out-of-line-payload-1", nil, "very-long-out-of-line-payload-2"]
      )
      imp_bools.as(Arrow::BooleanArray).to_a.should eq([nil, false, true, nil])
      imp_mismatched.as(Arrow::Int64Array).to_a.should eq([nil, 202_i64, nil])

      Arrow::CDataInterface.release_array(pointerof(c_strs))
      Arrow::CDataInterface.release_array(pointerof(c_bools))
      Arrow::CDataInterface.release_array(pointerof(c_mismatched))
      Arrow::CDataInterface.live_export_pins.should eq(0)

      imp_strs.release
      imp_bools.release
      imp_mismatched.release
    end
  end

  it "prevents pin leaks when export_batch fails mid-way and supports release_all_pins" do
    with_checked_pool do |pool|
      # Failed export_batch: valid column followed by unsupported custom ColumnArray
      schema = Arrow::Schema.new([
        Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("bad_col", Arrow::DataType.int64, nullable: false),
      ])
      ids = Arrow::Int64Array.from_values([1_i64, 2_i64], pool: pool)
      bad_col = UnsupportedExportTestArray.new(2)
      batch = Arrow::RecordBatch.new(schema, [ids, bad_col] of Arrow::ColumnArray)

      expect_raises(Arrow::UnsupportedError) do
        Arrow::CDataInterface.export_batch(batch, pool)
      end
      Arrow::CDataInterface.live_export_pins.should eq(0)
      batch.release
      pool.used_bytes.should eq(0_i64)

      # release_all_pins cleans up all outstanding pins cleanly and makes stale releases safe no-ops
      a1 = Arrow::Int64Array.from_values([10_i64, 20_i64], pool: pool)
      c_arr = Arrow::CDataInterface.export_array(a1)
      c_sch = Arrow::CDataInterface.export_field(Arrow::Field.new("x", Arrow::DataType.int64))
      a1.release
      Arrow::CDataInterface.live_export_pins.should eq(2)
      pool.used_bytes.should be > 0_i64

      released = Arrow::CDataInterface.release_all_pins
      released.should eq(2)
      Arrow::CDataInterface.live_export_pins.should eq(0)
      pool.used_bytes.should eq(0_i64)

      # Calling release on already-cleared C structs must be a safe no-op
      Arrow::CDataInterface.release_array(pointerof(c_arr))
      Arrow::CDataInterface.release_schema(pointerof(c_sch))
    end
  end

  it "roundtrips Field & Schema metadata binary format" do
    with_checked_pool do |pool|
      f_meta = {"ARROW:extension:name" => "arrow.custom", "empty" => "", "unit" => "usd"}
      s_meta = {"producer" => "arrow", "version" => "2"}
      schema = Arrow::Schema.new([
        Arrow::Field.new("amount", Arrow::DataType.decimal128(18, 2), nullable: true, metadata: f_meta),
        Arrow::Field.new("plain", Arrow::DataType.int64, nullable: false),
      ], metadata: s_meta)

      c_schema = Arrow::CDataInterface.export_schema(schema)
      imported = Arrow::CDataInterface.import_schema(pointerof(c_schema))

      imported.metadata.should eq(s_meta)
      imported[0].metadata.should eq(f_meta)
      imported[1].metadata.should be_nil

      Arrow::CDataInterface.release_schema(pointerof(c_schema))
      Arrow::CDataInterface.live_export_pins.should eq(0)
      pool.used_bytes.should eq(0_i64)
    end
  end

  it "exports and imports List, Struct, Map, Dictionary, Decimal128, BinaryView, Null, and Interval via C Data Interface" do
    with_checked_pool do |pool|
      list_dt = Arrow::DataType.list(Arrow::DataType.int64)
      struct_dt = Arrow::DataType.struct_type([{"k", Arrow::DataType.int32}, {"v", Arrow::DataType.utf8_view}])
      map_dt = Arrow::DataType.map(Arrow::DataType.utf8_view, Arrow::DataType.int64, keys_sorted: true)
      dict_dt = Arrow::DataType.dictionary(Arrow::DataType.int32, Arrow::DataType.utf8_view)
      dec_dt = Arrow::DataType.decimal128(18, 2)
      bin_dt = Arrow::DataType.binary_view
      null_dt = Arrow::DataType.null
      iv_ym_dt = Arrow::DataType.interval(Arrow::IntervalUnit::YearMonth)
      iv_dt_dt = Arrow::DataType.interval(Arrow::IntervalUnit::DayTime)
      iv_mdn_dt = Arrow::DataType.interval(Arrow::IntervalUnit::MonthDayNano)

      schema = Arrow::Schema.new([
        Arrow::Field.new("list_c", list_dt),
        Arrow::Field.new("struct_c", struct_dt),
        Arrow::Field.new("map_c", map_dt),
        Arrow::Field.new("dict_c", dict_dt),
        Arrow::Field.new("dec_c", dec_dt),
        Arrow::Field.new("bin_c", bin_dt),
        Arrow::Field.new("null_c", null_dt),
        Arrow::Field.new("iv_ym", iv_ym_dt),
        Arrow::Field.new("iv_dt", iv_dt_dt),
        Arrow::Field.new("iv_mdn", iv_mdn_dt),
      ])

      list_arr = Arrow::ListArray.from_int64_lists([[1_i64, 2_i64], nil, [3_i64]], pool: pool)

      s_k = Arrow::Int32Array.from_values([10_i32, 20_i32, 30_i32], pool: pool)
      s_v = Arrow::Utf8ViewArray.from_nullable(["a", "b", "long-struct-field-value"], pool: pool)
      s_val = Arrow::ValidityBitmap.from_bools([true, false, true], pool: pool)
      struct_arr = Arrow::StructArray.new(["k", "v"], [s_k, s_v] of Arrow::ColumnArray, 3, s_val)

      mk = Arrow::Utf8ViewArray.from_values(["x", "y", "z-long-map-key-payload"], pool: pool)
      mv = Arrow::Int64Array.from_values([100_i64, 200_i64, 300_i64], pool: pool)
      mb = Arrow::MapArrayBuilder.new(3, pool: pool)
      mb.append_map(2)
      mb.append_null
      mb.append_map(1)
      map_arr = mb.finish(mk, mv, map_dt)

      raw_u = Arrow::Utf8ViewArray.from_nullable(["east", nil, "east"], pool: pool)
      dict_arr = Arrow::DictionaryArray.encode(raw_u, pool: pool)
      raw_u.release

      dec_arr = Arrow::Decimal128Array.from_nullable([12345_i128, nil, -500_i128], 18, 2, pool: pool)
      bin_arr = Arrow::BinaryViewArray.from_nullable([Bytes[0, 1, 2], nil, Bytes[0, 255, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]], pool: pool)
      null_arr = Arrow::NullColumnArray.new(3)
      iv_ym = Arrow::IntervalArray.from_year_month([12_i32, nil, -6_i32], pool: pool)
      iv_dt = Arrow::IntervalArray.from_day_time([Arrow::IntervalDayTime.new(3, 500), nil, Arrow::IntervalDayTime.new(-1, 250)], pool: pool)
      iv_mdn = Arrow::IntervalArray.from_month_day_nano([
        Arrow::IntervalMonthDayNano.new(1, 2, 300_i64),
        nil,
        Arrow::IntervalMonthDayNano.new(-2, 5, -999_i64),
      ], pool: pool)

      batch = Arrow::RecordBatch.new(
        schema,
        [list_arr, struct_arr, map_arr, dict_arr, dec_arr, bin_arr, null_arr, iv_ym, iv_dt, iv_mdn] of Arrow::ColumnArray
      )

      c_schema, c_array = Arrow::CDataInterface.export_batch(batch, pool)
      batch.release

      imported = Arrow::CDataInterface.import_batch(pointerof(c_schema), pointerof(c_array), pool)
      imported.schema.should eq(schema)
      imported.schema.field("map_c").data_type.keys_sorted?.should be_true

      imp_list = imported["list_c"].as(Arrow::ListArray)
      imp_list.null?(1).should be_true
      s0 = imp_list.list_slice(0).as(Arrow::Int64Array)
      s0.to_a.should eq([1_i64, 2_i64])
      s0.release
      s2 = imp_list.list_slice(2).as(Arrow::Int64Array)
      s2.to_a.should eq([3_i64])
      s2.release

      imp_struct = imported["struct_c"].as(Arrow::StructArray)
      imp_struct.null?(1).should be_true
      imp_struct.child("k").as(Arrow::Int32Array).to_a.should eq([10_i32, 20_i32, 30_i32])
      imp_struct.child("v").as(Arrow::Utf8ViewArray).to_a.should eq(["a", "b", "long-struct-field-value"])

      imp_map = imported["map_c"].as(Arrow::MapArray)
      imp_map.null?(1).should be_true
      imp_map.map_length(0).should eq(2)
      imp_map.map_length(2).should eq(1)
      mk0 = imp_map.keys_slice(0).as(Arrow::Utf8ViewArray)
      mv0 = imp_map.values_slice(0).as(Arrow::Int64Array)
      mk0.to_a.should eq(["x", "y"])
      mv0.to_a.should eq([100_i64, 200_i64])
      mk0.release
      mv0.release

      imp_dict = imported["dict_c"].as(Arrow::DictionaryArray)
      imp_dict.value_string_at(0).should eq("east")
      imp_dict.value_string_at?(1).should be_nil
      imp_dict.value_string_at(2).should eq("east")

      imp_dec = imported["dec_c"].as(Arrow::Decimal128Array)
      imp_dec.to_a.should eq([12345_i128, nil, -500_i128])
      imp_dec.format_value(0).should eq("123.45")
      imp_dec.format_value(2).should eq("-5.00")

      imp_bin = imported["bin_c"].as(Arrow::BinaryViewArray)
      imp_bin[0].should eq(Bytes[0, 1, 2])
      imp_bin[1].should be_nil
      imp_bin[2].should eq(Bytes[0, 255, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])

      imp_null = imported["null_c"].as(Arrow::NullColumnArray)
      imp_null.length.should eq(3)
      imp_null.null_count.should eq(3)

      imported["iv_ym"].as(Arrow::IntervalArray).year_month_at(0).should eq(12_i32)
      imported["iv_ym"].as(Arrow::IntervalArray).year_month_at(1).should be_nil
      imported["iv_ym"].as(Arrow::IntervalArray).year_month_at(2).should eq(-6_i32)

      imported["iv_dt"].as(Arrow::IntervalArray).day_time_at(0).should eq(Arrow::IntervalDayTime.new(3, 500))
      imported["iv_dt"].as(Arrow::IntervalArray).day_time_at(1).should be_nil

      imported["iv_mdn"].as(Arrow::IntervalArray).month_day_nano_at(0).should eq(Arrow::IntervalMonthDayNano.new(1, 2, 300_i64))
      imported["iv_mdn"].as(Arrow::IntervalArray).month_day_nano_at(2).should eq(Arrow::IntervalMonthDayNano.new(-2, 5, -999_i64))

      Arrow::CDataInterface.release_array(pointerof(c_array))
      Arrow::CDataInterface.release_schema(pointerof(c_schema))
      Arrow::CDataInterface.live_export_pins.should eq(0)
      imported.release
    end
  end

  it "roundtrips multi-batch ArrowArrayStream (batch list and lazy producer) with zero leaks" do
    with_checked_pool do |pool|
      schema = Arrow::Schema.new([
        Arrow::Field.new("id", Arrow::DataType.int64, nullable: false, metadata: {"role" => "pk"}),
        Arrow::Field.new("name", Arrow::DataType.utf8_view, nullable: true),
      ], metadata: {"stream" => "test"})

      b1 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([1_i64, 2_i64], pool: pool),
        Arrow::Utf8ViewArray.from_nullable(["alice", nil], pool: pool),
      ] of Arrow::ColumnArray)
      b2 = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([3_i64], pool: pool),
        Arrow::Utf8ViewArray.from_nullable(["charlie-long-string-value"], pool: pool),
      ] of Arrow::ColumnArray)

      c_stream = Arrow::CDataInterface.export_stream(schema, [b1, b2], pool)
      b1.release
      b2.release

      imp_schema, imp_batches = Arrow::CDataInterface.import_stream(pointerof(c_stream), pool)
      imp_schema.should eq(schema)
      imp_schema.metadata.should eq({"stream" => "test"})
      imp_schema[0].metadata.should eq({"role" => "pk"})
      imp_batches.size.should eq(2)
      imp_batches[0]["id"].as(Arrow::Int64Array).to_a.should eq([1_i64, 2_i64])
      imp_batches[0]["name"].as(Arrow::Utf8ViewArray).to_a.should eq(["alice", nil])
      imp_batches[1]["id"].as(Arrow::Int64Array).to_a.should eq([3_i64])
      imp_batches[1]["name"].as(Arrow::Utf8ViewArray).to_a.should eq(["charlie-long-string-value"])

      Arrow::CDataInterface.release_stream(pointerof(c_stream))
      Arrow::CDataInterface.live_export_pins.should eq(0)
      imp_batches.each(&.release)

      # Lazy producer stream + early release cleans up cleanly
      emitted = 0
      producer = -> : Arrow::RecordBatch? {
        if emitted < 2
          emitted += 1
          Arrow::RecordBatch.new(schema, [
            Arrow::Int64Array.from_values([emitted.to_i64], pool: pool),
            Arrow::Utf8ViewArray.from_nullable(["row-#{emitted}"], pool: pool),
          ] of Arrow::ColumnArray)
        else
          nil
        end
      }
      lazy_stream = Arrow::CDataInterface.export_stream(schema, producer, pool)
      ls_schema, ls_batches = Arrow::CDataInterface.import_stream(pointerof(lazy_stream), pool)
      ls_schema.should eq(schema)
      ls_batches.size.should eq(2)
      ls_batches[0]["id"].as(Arrow::Int64Array).to_a.should eq([1_i64])
      ls_batches[1]["id"].as(Arrow::Int64Array).to_a.should eq([2_i64])
      Arrow::CDataInterface.release_stream(pointerof(lazy_stream))
      Arrow::CDataInterface.live_export_pins.should eq(0)
      ls_batches.each(&.release)
    end
  end

  it "roundtrips Decimal128 Arrow C Data Interface format strings" do
    d1 = Arrow::DataType.decimal128(18, 2)
    fmt = Arrow::CDataInterface.format_for(d1)
    fmt.should eq("d:18,2")
    Arrow::CDataInterface.data_type_from_format(fmt).should eq(d1)
    Arrow::CDataInterface.data_type_from_format("d:18,2,128").should eq(d1)

    d_neg = Arrow::DataType.decimal128(10, -2)
    Arrow::CDataInterface.format_for(d_neg).should eq("d:10,-2")
    Arrow::CDataInterface.data_type_from_format("d:10,-2").should eq(d_neg)
  end

  it "exports spec-compliant trailing variadic_buffer_sizes buffer for Utf8View and BinaryView" do
    with_checked_pool do |pool|
      # Inline-only Utf8View (0 data buffers -> n_buffers must still be 3)
      inline_only = Arrow::Utf8ViewArray.from_nullable(["a", "123456789012", nil], pool: pool)
      c_inline = Arrow::CDataInterface.export_array(inline_only)
      inline_only.release
      c_inline.n_buffers.should eq(3_i64)
      c_inline.buffers[2].null?.should be_false
      Arrow::CDataInterface.release_array(pointerof(c_inline))

      # Outline Utf8View (k >= 1 data buffers -> n_buffers == 3 + k, last buffer holds int64 byte lengths)
      outline = Arrow::Utf8ViewArray.from_nullable([
        "short",
        "a very long string exceeding the 12-byte inline threshold",
        nil,
      ], pool: pool)
      expected_sizes = outline.data_buffers.map(&.byte_length.to_i64)
      c_outline = Arrow::CDataInterface.export_array(outline)
      outline.release
      c_outline.n_buffers.should eq((3 + expected_sizes.size).to_i64)
      sizes_ptr = c_outline.buffers[2 + expected_sizes.size].as(Pointer(Int64))
      expected_sizes.each_with_index do |sz, idx|
        sizes_ptr[idx].should eq(sz)
      end
      Arrow::CDataInterface.release_array(pointerof(c_outline))

      # Outline BinaryView
      bin_outline = Arrow::BinaryViewArray.from_nullable([
        Bytes[0x01, 0x02],
        Bytes.new(24) { |i| i.to_u8 },
      ], pool: pool)
      bin_sizes = bin_outline.data_buffers.map(&.byte_length.to_i64)
      c_bin = Arrow::CDataInterface.export_array(bin_outline)
      bin_outline.release
      c_bin.n_buffers.should eq((3 + bin_sizes.size).to_i64)
      bin_sizes_ptr = c_bin.buffers[2 + bin_sizes.size].as(Pointer(Int64))
      bin_sizes.each_with_index do |sz, idx|
        bin_sizes_ptr[idx].should eq(sz)
      end
      Arrow::CDataInterface.release_array(pointerof(c_bin))
      Arrow::CDataInterface.live_export_pins.should eq(0)
    end
  end

  it "materializes ConstantArray cleanly on export_array, export_batch, and export_stream with zero leaks" do
    with_checked_pool do |pool|
      # Single ConstantArray via export_array (pool inferred automatically!)
      const_i64 = Arrow::ConstantArray.new(Arrow::Int64Array.from_values([42_i64], pool: pool), 4)
      c_const = Arrow::CDataInterface.export_array(const_i64)
      const_i64.release
      imp_const = Arrow::CDataInterface.import_array(pointerof(c_const), Arrow::DataType.int64, pool)
      imp_const.as(Arrow::Int64Array).to_a.should eq([42_i64, 42_i64, 42_i64, 42_i64])
      Arrow::CDataInterface.release_array(pointerof(c_const))
      imp_const.release

      # Batch & stream containing non-null and null ConstantArrays (primitive + Utf8View)
      schema = Arrow::Schema.new([
        Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("const_str", Arrow::DataType.utf8_view, nullable: false),
        Arrow::Field.new("const_null", Arrow::DataType.int64, nullable: true),
      ])
      b = Arrow::RecordBatch.new(schema, [
        Arrow::Int64Array.from_values([1_i64, 2_i64, 3_i64], pool: pool),
        Arrow::ConstantArray.new(Arrow::Utf8ViewArray.from_values(["long-constant-string-payload"], pool: pool), 3),
        Arrow::ConstantArray.new(Arrow::Int64Array.from_nullable([nil], pool: pool), 3),
      ] of Arrow::ColumnArray)

      c_schema, c_array = Arrow::CDataInterface.export_batch(b, pool)
      imp_b = Arrow::CDataInterface.import_batch(pointerof(c_schema), pointerof(c_array), pool)
      imp_b["id"].as(Arrow::Int64Array).to_a.should eq([1_i64, 2_i64, 3_i64])
      imp_b["const_str"].as(Arrow::Utf8ViewArray).to_a.should eq(
        ["long-constant-string-payload", "long-constant-string-payload", "long-constant-string-payload"]
      )
      imp_b["const_null"].as(Arrow::Int64Array).to_a.should eq([nil, nil, nil])
      Arrow::CDataInterface.release_array(pointerof(c_array))
      Arrow::CDataInterface.release_schema(pointerof(c_schema))
      imp_b.release

      # Stream export with ConstantArray
      c_stream = Arrow::CDataInterface.export_stream(schema, [b], pool)
      b.release
      s_schema, s_batches = Arrow::CDataInterface.import_stream(pointerof(c_stream), pool)
      s_schema.should eq(schema)
      s_batches.size.should eq(1)
      s_batches[0]["const_str"].as(Arrow::Utf8ViewArray).to_a.should eq(
        ["long-constant-string-payload", "long-constant-string-payload", "long-constant-string-payload"]
      )
      s_batches[0]["const_null"].as(Arrow::Int64Array).to_a.should eq([nil, nil, nil])
      Arrow::CDataInterface.release_stream(pointerof(c_stream))
      s_batches.each(&.release)
      Arrow::CDataInterface.live_export_pins.should eq(0)
    end
  end

  it "safely imports Dictionary arrays with Int8, UInt8, Int16, UInt16, UInt32, Int64, UInt64 keys and validates range" do
    with_checked_pool do |pool|
      dict_vals = Arrow::Utf8ViewArray.from_values(["red", "green", "blue-long-dictionary-string"], pool: pool)
      c_dict_vals = Arrow::CDataInterface.export_array(dict_vals)
      dict_vals.release

      # Helper to import a Dictionary C array with an exact-width key buffer
      # Int8 keys (4 bytes total — no 4x heap buffer over-read!)
      i8_keys = StaticArray[2_i8, 0_i8, 1_i8, 2_i8]
      valid_byte = StaticArray[0b0000_1101_u8] # index 1 is null
      bufs_i8 = StaticArray[valid_byte.to_unsafe.as(Void*), i8_keys.to_unsafe.as(Void*)]
      c_i8 = Arrow::ArrowCABI::ArrowArray.new
      c_i8.length = 4_i64
      c_i8.null_count = 1_i64
      c_i8.offset = 0_i64
      c_i8.n_buffers = 2_i64
      c_i8.buffers = bufs_i8.to_unsafe
      c_i8.dictionary = pointerof(c_dict_vals)

      imp_i8 = Arrow::CDataInterface.import_array(
        pointerof(c_i8),
        Arrow::DataType.dictionary(Arrow::DataType.int8, Arrow::DataType.utf8_view),
        pool
      ).as(Arrow::DictionaryArray)
      imp_i8.data_type.should eq(Arrow::DataType.dictionary(Arrow::DataType.int32, Arrow::DataType.utf8_view))
      (0...4).map { |i| imp_i8.value_string_at?(i) }.should eq(["blue-long-dictionary-string", nil, "green", "blue-long-dictionary-string"])
      imp_i8.release

      # UInt8 keys with offset=1
      u8_keys = StaticArray[99_u8, 1_u8, 2_u8, 0_u8]
      bufs_u8 = StaticArray[Pointer(Void).null, u8_keys.to_unsafe.as(Void*)]
      c_u8 = Arrow::ArrowCABI::ArrowArray.new
      c_u8.length = 3_i64
      c_u8.null_count = 0_i64
      c_u8.offset = 1_i64
      c_u8.n_buffers = 2_i64
      c_u8.buffers = bufs_u8.to_unsafe
      c_u8.dictionary = pointerof(c_dict_vals)
      imp_u8 = Arrow::CDataInterface.import_array(
        pointerof(c_u8),
        Arrow::DataType.dictionary(Arrow::DataType.uint8, Arrow::DataType.utf8_view),
        pool
      ).as(Arrow::DictionaryArray)
      (0...3).map { |i| imp_u8.value_string_at?(i) }.should eq(["green", "blue-long-dictionary-string", "red"])
      imp_u8.release

      # Int16 keys
      i16_keys = StaticArray[0_i16, 2_i16]
      bufs_i16 = StaticArray[Pointer(Void).null, i16_keys.to_unsafe.as(Void*)]
      c_i16 = Arrow::ArrowCABI::ArrowArray.new
      c_i16.length = 2_i64
      c_i16.null_count = 0_i64
      c_i16.n_buffers = 2_i64
      c_i16.buffers = bufs_i16.to_unsafe
      c_i16.dictionary = pointerof(c_dict_vals)
      imp_i16 = Arrow::CDataInterface.import_array(
        pointerof(c_i16),
        Arrow::DataType.dictionary(Arrow::DataType.int16, Arrow::DataType.utf8_view),
        pool
      ).as(Arrow::DictionaryArray)
      (0...2).map { |i| imp_i16.value_string_at?(i) }.should eq(["red", "blue-long-dictionary-string"])
      imp_i16.release

      # UInt16 keys
      u16_keys = StaticArray[1_u16, 0_u16]
      bufs_u16 = StaticArray[Pointer(Void).null, u16_keys.to_unsafe.as(Void*)]
      c_u16 = Arrow::ArrowCABI::ArrowArray.new
      c_u16.length = 2_i64
      c_u16.null_count = 0_i64
      c_u16.n_buffers = 2_i64
      c_u16.buffers = bufs_u16.to_unsafe
      c_u16.dictionary = pointerof(c_dict_vals)
      imp_u16 = Arrow::CDataInterface.import_array(
        pointerof(c_u16),
        Arrow::DataType.dictionary(Arrow::DataType.uint16, Arrow::DataType.utf8_view),
        pool
      ).as(Arrow::DictionaryArray)
      (0...2).map { |i| imp_u16.value_string_at?(i) }.should eq(["green", "red"])
      imp_u16.release

      # Int64 keys with garbage value in null slot (allowed!) vs out-of-range valid slot (CastError!)
      i64_keys = StaticArray[1_i64, Int64::MAX, 0_i64]
      valid_i64 = StaticArray[0b0000_0101_u8] # index 1 is null
      bufs_i64 = StaticArray[valid_i64.to_unsafe.as(Void*), i64_keys.to_unsafe.as(Void*)]
      c_i64 = Arrow::ArrowCABI::ArrowArray.new
      c_i64.length = 3_i64
      c_i64.null_count = 1_i64
      c_i64.n_buffers = 2_i64
      c_i64.buffers = bufs_i64.to_unsafe
      c_i64.dictionary = pointerof(c_dict_vals)
      imp_i64 = Arrow::CDataInterface.import_array(
        pointerof(c_i64),
        Arrow::DataType.dictionary(Arrow::DataType.int64, Arrow::DataType.utf8_view),
        pool
      ).as(Arrow::DictionaryArray)
      (0...3).map { |i| imp_i64.value_string_at?(i) }.should eq(["green", nil, "red"])
      imp_i64.release

      # Out-of-range UInt32 / Int64 / UInt64 valid key raises CastError with zero leaks
      bad_u32 = StaticArray[UInt32::MAX]
      bufs_bad_u32 = StaticArray[Pointer(Void).null, bad_u32.to_unsafe.as(Void*)]
      c_bad_u32 = Arrow::ArrowCABI::ArrowArray.new
      c_bad_u32.length = 1_i64
      c_bad_u32.null_count = 0_i64
      c_bad_u32.n_buffers = 2_i64
      c_bad_u32.buffers = bufs_bad_u32.to_unsafe
      c_bad_u32.dictionary = pointerof(c_dict_vals)
      expect_raises(Arrow::CastError) do
        Arrow::CDataInterface.import_array(
          pointerof(c_bad_u32),
          Arrow::DataType.dictionary(Arrow::DataType.uint32, Arrow::DataType.utf8_view),
          pool
        )
      end

      bad_u64 = StaticArray[UInt64::MAX]
      bufs_bad_u64 = StaticArray[Pointer(Void).null, bad_u64.to_unsafe.as(Void*)]
      c_bad_u64 = Arrow::ArrowCABI::ArrowArray.new
      c_bad_u64.length = 1_i64
      c_bad_u64.null_count = 0_i64
      c_bad_u64.n_buffers = 2_i64
      c_bad_u64.buffers = bufs_bad_u64.to_unsafe
      c_bad_u64.dictionary = pointerof(c_dict_vals)
      expect_raises(Arrow::CastError) do
        Arrow::CDataInterface.import_array(
          pointerof(c_bad_u64),
          Arrow::DataType.dictionary(Arrow::DataType.uint64, Arrow::DataType.utf8_view),
          pool
        )
      end

      # Batch import with Int8 dictionary column normalizes RecordBatch schema to Int32 index type
      batch_schema = Arrow::Schema.new([
        Arrow::Field.new("color", Arrow::DataType.dictionary(Arrow::DataType.int8, Arrow::DataType.utf8_view), nullable: true),
      ])
      c_batch_schema = Arrow::CDataInterface.export_schema(batch_schema)
      child_ptrs = StaticArray[pointerof(c_i8)]
      batch_bufs = StaticArray[Pointer(Void).null]
      c_batch = Arrow::ArrowCABI::ArrowArray.new
      c_batch.length = 4_i64
      c_batch.null_count = 0_i64
      c_batch.n_buffers = 1_i64
      c_batch.buffers = batch_bufs.to_unsafe
      c_batch.n_children = 1_i64
      c_batch.children = child_ptrs.to_unsafe

      imp_batch = Arrow::CDataInterface.import_batch(pointerof(c_batch_schema), pointerof(c_batch), pool)
      imp_batch.schema[0].data_type.should eq(Arrow::DataType.dictionary(Arrow::DataType.int32, Arrow::DataType.utf8_view))
      imp_col = imp_batch["color"].as(Arrow::DictionaryArray)
      (0...4).map { |i| imp_col.value_string_at?(i) }.should eq(["blue-long-dictionary-string", nil, "green", "blue-long-dictionary-string"])
      imp_batch.release

      Arrow::CDataInterface.release_schema(pointerof(c_batch_schema))
      Arrow::CDataInterface.release_array(pointerof(c_dict_vals))
      Arrow::CDataInterface.live_export_pins.should eq(0)
    end
  end

  it "imports standard Arrow Utf8 ('u'), LargeUtf8 ('U'), Binary ('z'), and LargeBinary ('Z') formats" do
    Arrow::CDataInterface.data_type_from_format("u").should eq(Arrow::DataType.utf8_view)
    Arrow::CDataInterface.data_type_from_format("U").should eq(Arrow::DataType.utf8_view)
    Arrow::CDataInterface.data_type_from_format("z").should eq(Arrow::DataType.binary_view)
    Arrow::CDataInterface.data_type_from_format("Z").should eq(Arrow::DataType.binary_view)

    # Multi-byte UTF-8 malformed format string must not raise IndexError
    expect_raises(Arrow::UnsupportedError) do
      Arrow::CDataInterface.data_type_from_format("ts\u00e9:UTC")
    end

    with_checked_pool do |pool|
      # Utf8 ("u"): ["hi", nil, "a-very-long-utf8-string", ""]
      u_data = "hia-very-long-utf8-string".to_slice
      u_offsets = StaticArray[0_i32, 2_i32, 2_i32, 25_i32, 25_i32]
      u_valid = StaticArray[0b0000_1101_u8]
      u_bufs = StaticArray[u_valid.to_unsafe.as(Void*), u_offsets.to_unsafe.as(Void*), u_data.to_unsafe.as(Void*)]
      c_u_arr = Arrow::ArrowCABI::ArrowArray.new
      c_u_arr.length = 4_i64
      c_u_arr.null_count = 1_i64
      c_u_arr.n_buffers = 3_i64
      c_u_arr.buffers = u_bufs.to_unsafe

      fmt_u = "u"
      name_u = "s32"
      c_u_sch = Arrow::ArrowCABI::ArrowSchema.new
      c_u_sch.format = fmt_u.to_unsafe.as(LibC::Char*)
      c_u_sch.name = name_u.to_unsafe.as(LibC::Char*)
      c_u_sch.flags = Arrow::ArrowCABI::ARROW_FLAG_NULLABLE

      imp_u = Arrow::CDataInterface.import_array(pointerof(c_u_arr), pointerof(c_u_sch), pool).as(Arrow::Utf8ViewArray)
      imp_u.to_a.should eq(["hi", nil, "a-very-long-utf8-string", ""])
      imp_u.release

      # LargeUtf8 ("U") with offset=1, len=3: [nil, "a-very-long-utf8-string", ""]
      lu_offsets = StaticArray[0_i64, 2_i64, 2_i64, 25_i64, 25_i64]
      lu_bufs = StaticArray[u_valid.to_unsafe.as(Void*), lu_offsets.to_unsafe.as(Void*), u_data.to_unsafe.as(Void*)]
      c_lu_arr = Arrow::ArrowCABI::ArrowArray.new
      c_lu_arr.length = 3_i64
      c_lu_arr.null_count = 1_i64
      c_lu_arr.offset = 1_i64
      c_lu_arr.n_buffers = 3_i64
      c_lu_arr.buffers = lu_bufs.to_unsafe

      fmt_lu = "U"
      name_lu = "s64"
      c_lu_sch = Arrow::ArrowCABI::ArrowSchema.new
      c_lu_sch.format = fmt_lu.to_unsafe.as(LibC::Char*)
      c_lu_sch.name = name_lu.to_unsafe.as(LibC::Char*)
      c_lu_sch.flags = Arrow::ArrowCABI::ARROW_FLAG_NULLABLE

      imp_lu = Arrow::CDataInterface.import_array(pointerof(c_lu_arr), pointerof(c_lu_sch), pool).as(Arrow::Utf8ViewArray)
      imp_lu.to_a.should eq([nil, "a-very-long-utf8-string", ""])
      imp_lu.release

      # Binary ("z") and LargeBinary ("Z") inside a RecordBatch via import_batch
      z_data = Bytes[0x00, 0x01, 0x02, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C]
      z_offsets = StaticArray[0_i32, 3_i32, 3_i32, 16_i32]
      lz_offsets = StaticArray[0_i64, 3_i64, 3_i64, 16_i64]
      z_valid = StaticArray[0b0000_0101_u8]
      z_bufs = StaticArray[z_valid.to_unsafe.as(Void*), z_offsets.to_unsafe.as(Void*), z_data.to_unsafe.as(Void*)]
      lz_bufs = StaticArray[z_valid.to_unsafe.as(Void*), lz_offsets.to_unsafe.as(Void*), z_data.to_unsafe.as(Void*)]

      c_z_arr = Arrow::ArrowCABI::ArrowArray.new
      c_z_arr.length = 3_i64
      c_z_arr.null_count = 1_i64
      c_z_arr.n_buffers = 3_i64
      c_z_arr.buffers = z_bufs.to_unsafe

      c_lz_arr = Arrow::ArrowCABI::ArrowArray.new
      c_lz_arr.length = 3_i64
      c_lz_arr.null_count = 1_i64
      c_lz_arr.n_buffers = 3_i64
      c_lz_arr.buffers = lz_bufs.to_unsafe

      fmt_z = "z"
      name_z = "b32"
      c_z_sch = Arrow::ArrowCABI::ArrowSchema.new
      c_z_sch.format = fmt_z.to_unsafe.as(LibC::Char*)
      c_z_sch.name = name_z.to_unsafe.as(LibC::Char*)
      c_z_sch.flags = Arrow::ArrowCABI::ARROW_FLAG_NULLABLE

      fmt_lz = "Z"
      name_lz = "b64"
      c_lz_sch = Arrow::ArrowCABI::ArrowSchema.new
      c_lz_sch.format = fmt_lz.to_unsafe.as(LibC::Char*)
      c_lz_sch.name = name_lz.to_unsafe.as(LibC::Char*)
      c_lz_sch.flags = Arrow::ArrowCABI::ARROW_FLAG_NULLABLE

      fmt_struct = "+s"
      name_root = ""
      sch_children = StaticArray[pointerof(c_z_sch), pointerof(c_lz_sch)]
      c_root_sch = Arrow::ArrowCABI::ArrowSchema.new
      c_root_sch.format = fmt_struct.to_unsafe.as(LibC::Char*)
      c_root_sch.name = name_root.to_unsafe.as(LibC::Char*)
      c_root_sch.n_children = 2_i64
      c_root_sch.children = sch_children.to_unsafe

      arr_children = StaticArray[pointerof(c_z_arr), pointerof(c_lz_arr)]
      root_bufs = StaticArray[Pointer(Void).null]
      c_root_arr = Arrow::ArrowCABI::ArrowArray.new
      c_root_arr.length = 3_i64
      c_root_arr.null_count = 0_i64
      c_root_arr.n_buffers = 1_i64
      c_root_arr.buffers = root_bufs.to_unsafe
      c_root_arr.n_children = 2_i64
      c_root_arr.children = arr_children.to_unsafe

      imp_bin_batch = Arrow::CDataInterface.import_batch(pointerof(c_root_sch), pointerof(c_root_arr), pool)
      expected_bins = [Bytes[0x00, 0x01, 0x02], nil, z_data[3..]]
      imp_bin_batch["b32"].as(Arrow::BinaryViewArray).to_a.should eq(expected_bins)
      imp_bin_batch["b64"].as(Arrow::BinaryViewArray).to_a.should eq(expected_bins)
      imp_bin_batch.release

      # Invalid decreasing offsets rejected with SchemaError
      bad_offsets = StaticArray[0_i32, 5_i32, 2_i32]
      bad_bufs = StaticArray[Pointer(Void).null, bad_offsets.to_unsafe.as(Void*), u_data.to_unsafe.as(Void*)]
      c_bad_u = Arrow::ArrowCABI::ArrowArray.new
      c_bad_u.length = 2_i64
      c_bad_u.null_count = 0_i64
      c_bad_u.n_buffers = 3_i64
      c_bad_u.buffers = bad_bufs.to_unsafe
      expect_raises(Arrow::SchemaError) do
        Arrow::CDataInterface.import_array(pointerof(c_bad_u), pointerof(c_u_sch), pool)
      end
    end
  end

  it "honors top-level offset > 0 in import_batch_with_schema and validates child lengths" do
    with_checked_pool do |pool|
      schema = Arrow::Schema.new([
        Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("note", Arrow::DataType.utf8_view, nullable: true),
      ])
      ids = Arrow::Int64Array.from_values([10_i64, 20_i64, 30_i64, 40_i64, 50_i64], pool: pool)
      notes = Arrow::Utf8ViewArray.from_nullable(["a", "b", "c-long-string-entry", nil, "e"], pool: pool)
      c_ids = Arrow::CDataInterface.export_array(ids)
      c_notes = Arrow::CDataInterface.export_array(notes)
      ids.release
      notes.release

      children = StaticArray[pointerof(c_ids), pointerof(c_notes)]
      root_bufs = StaticArray[Pointer(Void).null]
      c_batch = Arrow::ArrowCABI::ArrowArray.new
      c_batch.length = 3_i64
      c_batch.offset = 1_i64
      c_batch.null_count = 0_i64
      c_batch.n_buffers = 1_i64
      c_batch.buffers = root_bufs.to_unsafe
      c_batch.n_children = 2_i64
      c_batch.children = children.to_unsafe

      imp = Arrow::CDataInterface.import_batch_with_schema(schema, pointerof(c_batch), pool)
      imp.row_count.should eq(3)
      imp["id"].as(Arrow::Int64Array).to_a.should eq([20_i64, 30_i64, 40_i64])
      imp["note"].as(Arrow::Utf8ViewArray).to_a.should eq(["b", "c-long-string-entry", nil])
      imp.release

      # Offset + length exceeding child length raises SchemaError with zero leaks
      c_batch.offset = 4_i64
      c_batch.length = 3_i64
      expect_raises(Arrow::SchemaError) do
        Arrow::CDataInterface.import_batch_with_schema(schema, pointerof(c_batch), pool)
      end

      # Null children pointer when n_cols > 0 raises SchemaError
      c_batch.offset = 0_i64
      c_batch.length = 1_i64
      c_batch.children = Pointer(Arrow::ArrowCABI::ArrowArray*).null
      expect_raises(Arrow::SchemaError) do
        Arrow::CDataInterface.import_batch_with_schema(schema, pointerof(c_batch), pool)
      end

      Arrow::CDataInterface.release_array(pointerof(c_ids))
      Arrow::CDataInterface.release_array(pointerof(c_notes))
      Arrow::CDataInterface.live_export_pins.should eq(0)
    end
  end

  it "validates Utf8View and BinaryView buffers, view lengths, buffer indices, and offsets" do
    with_checked_pool do |pool|
      # 1. Negative view length
      neg_len_view = StaticArray[Arrow::StringView.new(-1, 0_u32, 0, 0)]
      sizes0 = StaticArray[0_i64]
      bufs1 = StaticArray[Pointer(Void).null, neg_len_view.to_unsafe.as(Void*), sizes0.to_unsafe.as(Void*)]
      c1 = Arrow::ArrowCABI::ArrowArray.new
      c1.length = 1_i64
      c1.n_buffers = 3_i64
      c1.buffers = bufs1.to_unsafe
      expect_raises(Arrow::SchemaError) { Arrow::CDataInterface.import_array(pointerof(c1), Arrow::DataType.utf8_view, pool) }
      expect_raises(Arrow::SchemaError) { Arrow::CDataInterface.import_array(pointerof(c1), Arrow::DataType.binary_view, pool) }

      # 2. Null views buffer when len > 0
      bufs_null_v = StaticArray[Pointer(Void).null, Pointer(Void).null, sizes0.to_unsafe.as(Void*)]
      c2 = Arrow::ArrowCABI::ArrowArray.new
      c2.length = 1_i64
      c2.n_buffers = 3_i64
      c2.buffers = bufs_null_v.to_unsafe
      expect_raises(Arrow::SchemaError) { Arrow::CDataInterface.import_array(pointerof(c2), Arrow::DataType.utf8_view, pool) }

      # 3. Negative buffer_offset on outline view
      data_bytes = Bytes.new(32, 'x'.ord.to_u8)
      sizes1 = StaticArray[32_i64]
      neg_off_view = StaticArray[Arrow::StringView.new(16, 0x7878_7878_u32, 0, -4)]
      bufs3 = StaticArray[Pointer(Void).null, neg_off_view.to_unsafe.as(Void*), data_bytes.to_unsafe.as(Void*), sizes1.to_unsafe.as(Void*)]
      c3 = Arrow::ArrowCABI::ArrowArray.new
      c3.length = 1_i64
      c3.n_buffers = 4_i64
      c3.buffers = bufs3.to_unsafe
      expect_raises(Arrow::SchemaError) { Arrow::CDataInterface.import_array(pointerof(c3), Arrow::DataType.utf8_view, pool) }

      # 4. Out-of-bounds buffer_index
      bad_bidx_view = StaticArray[Arrow::StringView.new(16, 0x7878_7878_u32, 2, 0)]
      bufs4 = StaticArray[Pointer(Void).null, bad_bidx_view.to_unsafe.as(Void*), data_bytes.to_unsafe.as(Void*), sizes1.to_unsafe.as(Void*)]
      c4 = Arrow::ArrowCABI::ArrowArray.new
      c4.length = 1_i64
      c4.n_buffers = 4_i64
      c4.buffers = bufs4.to_unsafe
      expect_raises(Arrow::SchemaError) { Arrow::CDataInterface.import_array(pointerof(c4), Arrow::DataType.utf8_view, pool) }

      # 5. Slice exceeding variadic buffer size
      oob_slice_view = StaticArray[Arrow::StringView.new(20, 0x7878_7878_u32, 0, 16)]
      bufs5 = StaticArray[Pointer(Void).null, oob_slice_view.to_unsafe.as(Void*), data_bytes.to_unsafe.as(Void*), sizes1.to_unsafe.as(Void*)]
      c5 = Arrow::ArrowCABI::ArrowArray.new
      c5.length = 1_i64
      c5.n_buffers = 4_i64
      c5.buffers = bufs5.to_unsafe
      expect_raises(Arrow::SchemaError) { Arrow::CDataInterface.import_array(pointerof(c5), Arrow::DataType.utf8_view, pool) }

      # 6. Null data buffer referenced by outline view
      ok_view = StaticArray[Arrow::StringView.new(16, 0x7878_7878_u32, 0, 0)]
      bufs6 = StaticArray[Pointer(Void).null, ok_view.to_unsafe.as(Void*), Pointer(Void).null, sizes1.to_unsafe.as(Void*)]
      c6 = Arrow::ArrowCABI::ArrowArray.new
      c6.length = 1_i64
      c6.n_buffers = 4_i64
      c6.buffers = bufs6.to_unsafe
      expect_raises(Arrow::SchemaError) { Arrow::CDataInterface.import_array(pointerof(c6), Arrow::DataType.utf8_view, pool) }

      # 7. Empty len == 0 Utf8View with null views buffer imports cleanly
      c_empty = Arrow::ArrowCABI::ArrowArray.new
      c_empty.length = 0_i64
      c_empty.n_buffers = 3_i64
      c_empty.buffers = bufs_null_v.to_unsafe
      imp_empty = Arrow::CDataInterface.import_array(pointerof(c_empty), Arrow::DataType.utf8_view, pool).as(Arrow::Utf8ViewArray)
      imp_empty.length.should eq(0)
      imp_empty.release
    end
  end

  it "validates FFI inputs, empty List/Map with null offsets, ordered dictionary flag, and word-wise bitmaps" do
    with_checked_pool do |pool|
      # Empty List and Map with null offsets buffer
      empty_vals = Arrow::Int64Array.from_values([] of Int64, pool: pool)
      c_empty_vals = Arrow::CDataInterface.export_array(empty_vals)
      empty_vals.release

      null_bufs = StaticArray[Pointer(Void).null, Pointer(Void).null]
      list_children = StaticArray[pointerof(c_empty_vals)]
      c_empty_list = Arrow::ArrowCABI::ArrowArray.new
      c_empty_list.length = 0_i64
      c_empty_list.null_count = 0_i64
      c_empty_list.n_buffers = 2_i64
      c_empty_list.buffers = null_bufs.to_unsafe
      c_empty_list.n_children = 1_i64
      c_empty_list.children = list_children.to_unsafe

      imp_list = Arrow::CDataInterface.import_array(pointerof(c_empty_list), Arrow::DataType.list(Arrow::DataType.int64), pool).as(Arrow::ListArray)
      imp_list.length.should eq(0)
      imp_list.offsets_ptr[0].should eq(0_i32)
      imp_list.release
      Arrow::CDataInterface.release_array(pointerof(c_empty_vals))

      empty_entries = Arrow::StructArray.new(
        ["key", "value"],
        [Arrow::Utf8ViewArray.from_values([] of String, pool: pool), Arrow::Int64Array.from_values([] of Int64, pool: pool)] of Arrow::ColumnArray,
        0
      )
      c_empty_entries = Arrow::CDataInterface.export_array(empty_entries)
      empty_entries.release
      map_children = StaticArray[pointerof(c_empty_entries)]
      c_empty_map = Arrow::ArrowCABI::ArrowArray.new
      c_empty_map.length = 0_i64
      c_empty_map.null_count = 0_i64
      c_empty_map.n_buffers = 2_i64
      c_empty_map.buffers = null_bufs.to_unsafe
      c_empty_map.n_children = 1_i64
      c_empty_map.children = map_children.to_unsafe

      imp_map = Arrow::CDataInterface.import_array(
        pointerof(c_empty_map),
        Arrow::DataType.map(Arrow::DataType.utf8_view, Arrow::DataType.int64),
        pool
      ).as(Arrow::MapArray)
      imp_map.length.should eq(0)
      imp_map.offsets_ptr[0].should eq(0_i32)
      imp_map.release
      Arrow::CDataInterface.release_array(pointerof(c_empty_entries))

      # ARROW_FLAG_DICTIONARY_ORDERED round-trip
      ordered_dict_dt = Arrow::DataType.new(
        Arrow::TypeKind::Dictionary,
        child_types: [Arrow::DataType.int32, Arrow::DataType.utf8_view],
        keys_sorted: true
      )
      c_ord_field = Arrow::CDataInterface.export_field(Arrow::Field.new("ord_d", ordered_dict_dt))
      (c_ord_field.flags & Arrow::ArrowCABI::ARROW_FLAG_DICTIONARY_ORDERED).should_not eq(0_i64)
      imp_ord_field = Arrow::CDataInterface.import_field(pointerof(c_ord_field))
      imp_ord_field.data_type.keys_sorted?.should be_true
      imp_ord_field.data_type.should eq(ordered_dict_dt)
      Arrow::CDataInterface.release_schema(pointerof(c_ord_field))

      # null_count > 0 with null validity buffer raises SchemaError
      vals_i64 = StaticArray[1_i64, 2_i64]
      bufs_missing_val = StaticArray[Pointer(Void).null, vals_i64.to_unsafe.as(Void*)]
      c_bad_null = Arrow::ArrowCABI::ArrowArray.new
      c_bad_null.length = 2_i64
      c_bad_null.null_count = 1_i64
      c_bad_null.n_buffers = 2_i64
      c_bad_null.buffers = bufs_missing_val.to_unsafe
      expect_raises(Arrow::SchemaError) do
        Arrow::CDataInterface.import_array(pointerof(c_bad_null), Arrow::DataType.int64, pool)
      end

      # Negative length / offset rejected
      c_neg = Arrow::ArrowCABI::ArrowArray.new
      c_neg.length = -1_i64
      expect_raises(Arrow::SchemaError) { Arrow::CDataInterface.import_array(pointerof(c_neg), Arrow::DataType.int64, pool) }
      c_neg.length = 1_i64
      c_neg.offset = -2_i64
      expect_raises(Arrow::SchemaError) { Arrow::CDataInterface.import_array(pointerof(c_neg), Arrow::DataType.int64, pool) }

      # Null stream callbacks rejected cleanly
      c_null_stream = Arrow::ArrowCABI::ArrowArrayStream.new
      expect_raises(Arrow::SchemaError) { Arrow::CDataInterface.import_stream_schema(pointerof(c_null_stream)) }
      expect_raises(Arrow::SchemaError) { Arrow::CDataInterface.import_stream(pointerof(c_null_stream), pool) }

      # Stream producer error does not unwind across C ABI and reports get_last_error
      err_schema = Arrow::Schema.new([Arrow::Field.new("x", Arrow::DataType.int64)])
      bad_producer = -> : Arrow::RecordBatch? { raise "producer exploded" }
      c_err_stream = Arrow::CDataInterface.export_stream(err_schema, bad_producer, pool)
      expect_raises(Arrow::Error, /producer exploded/) do
        Arrow::CDataInterface.import_stream(pointerof(c_err_stream), pool)
      end
      Arrow::CDataInterface.release_stream(pointerof(c_err_stream))

      # Multi-word bitmap copy across arbitrary bit offsets (0, 1, 3, 7, 8, 13, 65)
      bool_vals = Array(Bool?).new(150) { |i| i % 5 == 0 ? nil : (i % 3 == 0) }
      full_bools = Arrow::BooleanArray.from_nullable(bool_vals, pool: pool)
      [0, 1, 3, 7, 8, 13, 65].each do |off|
        slice_len = 150 - off - 3
        sliced = full_bools.slice(off, slice_len)
        c_b = Arrow::CDataInterface.export_array(sliced)
        sliced.release
        imp_b = Arrow::CDataInterface.import_array(pointerof(c_b), Arrow::DataType.boolean, pool).as(Arrow::BooleanArray)
        imp_b.to_a.should eq(bool_vals[off, slice_len])
        Arrow::CDataInterface.release_array(pointerof(c_b))
        imp_b.release
      end
      full_bools.release

      # Negative metadata klen/vlen rejected
      bad_meta_k = StaticArray[1_i32, -5_i32]
      expect_raises(Arrow::SchemaError) do
        Arrow::CDataInterface.decode_metadata(bad_meta_k.to_unsafe.as(LibC::Char*))
      end
      bad_meta_v = StaticArray[1_i32, 0_i32, -3_i32]
      expect_raises(Arrow::SchemaError) do
        Arrow::CDataInterface.decode_metadata(bad_meta_v.to_unsafe.as(LibC::Char*))
      end

      Arrow::CDataInterface.live_export_pins.should eq(0)
    end
  end

  it "releases all partial allocations on MemoryLimitError during complex nested FFI import" do
    with_checked_pool do |src_pool|
      list_dt = Arrow::DataType.list(Arrow::DataType.int64)
      struct_dt = Arrow::DataType.struct_type([{"k", Arrow::DataType.int32}, {"v", Arrow::DataType.utf8_view}])
      map_dt = Arrow::DataType.map(Arrow::DataType.utf8_view, Arrow::DataType.int64)
      dict_dt = Arrow::DataType.dictionary(Arrow::DataType.int32, Arrow::DataType.utf8_view)
      schema = Arrow::Schema.new([
        Arrow::Field.new("l", list_dt),
        Arrow::Field.new("s", struct_dt),
        Arrow::Field.new("m", map_dt),
        Arrow::Field.new("d", dict_dt),
      ])

      list_arr = Arrow::ListArray.from_int64_lists([[1_i64, 2_i64], nil, [3_i64]], pool: src_pool)
      s_k = Arrow::Int32Array.from_values([10_i32, 20_i32, 30_i32], pool: src_pool)
      s_v = Arrow::Utf8ViewArray.from_nullable(["a", "b", "long-struct-field-value"], pool: src_pool)
      struct_arr = Arrow::StructArray.new(["k", "v"], [s_k, s_v] of Arrow::ColumnArray, 3)
      mk = Arrow::Utf8ViewArray.from_values(["x", "y", "z-long-map-key-payload"], pool: src_pool)
      mv = Arrow::Int64Array.from_values([100_i64, 200_i64, 300_i64], pool: src_pool)
      mb = Arrow::MapArrayBuilder.new(3, pool: src_pool)
      mb.append_map(2)
      mb.append_null
      mb.append_map(1)
      map_arr = mb.finish(mk, mv, map_dt)
      raw_u = Arrow::Utf8ViewArray.from_nullable(["east", nil, "long-dict-value-entry"], pool: src_pool)
      dict_arr = Arrow::DictionaryArray.encode(raw_u, pool: src_pool)
      raw_u.release

      batch = Arrow::RecordBatch.new(schema, [list_arr, struct_arr, map_arr, dict_arr] of Arrow::ColumnArray)
      c_schema, c_array = Arrow::CDataInterface.export_batch(batch, src_pool)
      batch.release

      [64_i64, 128_i64, 256_i64, 384_i64, 512_i64, 768_i64, 1024_i64].each do |lim|
        with_checked_pool(limit_bytes: lim) do |imp_pool|
          begin
            imp = Arrow::CDataInterface.import_batch(pointerof(c_schema), pointerof(c_array), imp_pool)
            imp.release
          rescue Arrow::MemoryLimitError
            imp_pool.used_bytes.should eq(0_i64)
            imp_pool.live_allocations.should eq(0_i64)
          end
        end
      end

      Arrow::CDataInterface.release_array(pointerof(c_array))
      Arrow::CDataInterface.release_schema(pointerof(c_schema))
      Arrow::CDataInterface.live_export_pins.should eq(0)
    end
  end
end
