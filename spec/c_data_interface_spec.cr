require "./spec_helper"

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
      # Failed export_batch: valid column followed by unsupported ConstantArray
      schema = Arrow::Schema.new([
        Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("const_col", Arrow::DataType.int64, nullable: false),
      ])
      ids = Arrow::Int64Array.from_values([1_i64, 2_i64], pool: pool)
      const_col = Arrow::ConstantArray.new(Arrow::Int64Array.from_values([99_i64], pool: pool), 2)
      batch = Arrow::RecordBatch.new(schema, [ids, const_col] of Arrow::ColumnArray)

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
end
