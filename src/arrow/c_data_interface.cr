require "sync"

require "arrow-array"
require "arrow-select"
require "./c_data_interface/*"

module Arrow
  # Official Apache Arrow C Data Interface & C Stream Interface ABI structs
  # (`ArrowSchema`, `ArrowArray`, `ArrowArrayStream`).
  # Enables zero-copy FFI interchange with DuckDB, Arrow C++, Polars, and PyArrow.
  lib ArrowCABI
    # Flag bit indicating that dictionary values are ordered.
    ARROW_FLAG_DICTIONARY_ORDERED = 1_i64
    # Flag bit indicating that a field permits null values.
    ARROW_FLAG_NULLABLE = 2_i64
    # Flag bit indicating that map keys are sorted.
    ARROW_FLAG_MAP_KEYS_SORTED = 4_i64

    # C ABI layout for an Apache Arrow schema or field descriptor.
    struct ArrowSchema
      format : LibC::Char*
      name : LibC::Char*
      metadata : LibC::Char*
      flags : Int64
      n_children : Int64
      children : ArrowSchema**
      dictionary : ArrowSchema*
      release : (ArrowSchema* -> Void)
      private_data : Void*
    end

    # C ABI layout for an Apache Arrow columnar array or struct batch.
    struct ArrowArray
      length : Int64
      null_count : Int64
      offset : Int64
      n_buffers : Int64
      n_children : Int64
      buffers : Void**
      children : ArrowArray**
      dictionary : ArrowArray*
      release : (ArrowArray* -> Void)
      private_data : Void*
    end

    # C ABI layout for an Apache Arrow pull-based `ArrowArrayStream`.
    struct ArrowArrayStream
      get_schema : (ArrowArrayStream*, ArrowSchema* -> Int32)
      get_next : (ArrowArrayStream*, ArrowArray* -> Int32)
      get_last_error : (ArrowArrayStream* -> LibC::Char*)
      release : (ArrowArrayStream* -> Void)
      private_data : Void*
    end
  end

  # Arrow C Data Interface & C Stream Interface export/import bridge.
  #
  # Exported buffers point directly at Arrow's 64-byte aligned off-GC memory
  # (zero data copies!). Retained handles are kept alive in a thread-safe pin
  # table until the consumer invokes the Arrow C `release` callback.
  #
  # Imports borrow the producer's memory when they own the `ArrowArray`: always for
  # streams, and for single arrays and batches with `move: true`. The producer's `release`
  # then runs once the last imported array using its memory is released. Small buffers,
  # validity, booleans and anything whose layout differs from Arrow's own are copied.
  #
  # ```
  # pool = Arrow::MemoryPool.new
  # schema = Arrow::Schema.new([Arrow::Field.new("x", Arrow::DataType.int64, nullable: false)])
  # batch = Arrow::RecordBatch.new(schema, [Arrow::Int64Array.from_values([1_i64, 2_i64], pool: pool)] of Arrow::ColumnArray)
  # c_schema, c_array = Arrow::CDataInterface.export_batch(batch, pool: pool)
  # roundtrip = Arrow::CDataInterface.import_batch(pointerof(c_schema), pointerof(c_array), pool: pool)
  # roundtrip.row_count # => 2
  # Arrow::CDataInterface.release_array(pointerof(c_array))
  # Arrow::CDataInterface.release_schema(pointerof(c_schema))
  # roundtrip.release
  # batch.release
  # ```
  module CDataInterface
    extend self

    # How strings and binary values are exported.
    enum StringLayout : UInt8
      # As Arrow has them: `Utf8View` and `BinaryView`, without copying.
      Views
      # As `Utf8` and `Binary`, for consumers that do not know views. Copies the values, of
      # which one array can hold no more than 2 GiB.
      Offsets
      # As `LargeUtf8` and `LargeBinary`, whose 64-bit offsets set no such limit.
      LargeOffsets
    end

    private enum WireLayout : UInt8
      Default
      Utf8
      LargeUtf8
      Binary
      LargeBinary
      LargeList
      LargeListView
    end

    # Preserves exact C wire-format distinctions (e.g. `"u"`/`"U"`/`"z"`/`"Z"` vs `"vu"`/`"vz"`,
    # 64-bit list offsets, and narrow dictionary index widths) across schema-driven imports without modifying `DataType`.
    private class WireFieldInfo
      getter data_type : DataType
      getter layout : WireLayout
      getter children : Array(WireFieldInfo)?
      getter dictionary : WireFieldInfo?
      getter? needs_wire_tracking : Bool

      def initialize(
        @data_type : DataType,
        @layout : WireLayout = WireLayout::Default,
        @children : Array(WireFieldInfo)? = nil,
        @dictionary : WireFieldInfo? = nil,
      )
        needs = !@layout.default? ||
                (@data_type.dictionary? && !@data_type.dict_index_type.kind.int32?)
        if !needs && (d = @dictionary)
          needs = d.needs_wire_tracking?
        end
        if !needs && (cs = @children)
          needs = cs.any?(&.needs_wire_tracking?)
        end
        @needs_wire_tracking = needs
      end
    end

    # Holds retained off-GC arrays and C pointer arrays for an exported `ArrowArray`.
    private class ArrayExportPin
      getter owned_array : ColumnArray?
      getter buffer_ptrs : Pointer(Void*)
      getter child_ptrs : Pointer(ArrowCABI::ArrowArray*)
      getter child_structs : Pointer(ArrowCABI::ArrowArray)
      getter child_count : Int32
      getter owned_buffers : Array(AlignedBuffer)?
      getter dictionary_struct : Pointer(ArrowCABI::ArrowArray)
      getter exported_offset : Int64

      def initialize(
        @owned_array : ColumnArray? = nil,
        @buffer_ptrs : Pointer(Void*) = Pointer(Void*).null,
        @child_ptrs : Pointer(ArrowCABI::ArrowArray*) = Pointer(ArrowCABI::ArrowArray*).null,
        @child_structs : Pointer(ArrowCABI::ArrowArray) = Pointer(ArrowCABI::ArrowArray).null,
        @child_count : Int32 = 0,
        @owned_buffers : Array(AlignedBuffer)? = nil,
        @dictionary_struct : Pointer(ArrowCABI::ArrowArray) = Pointer(ArrowCABI::ArrowArray).null,
        @exported_offset : Int64 = 0_i64,
      )
      end

      def release_all : Nil
        @owned_array.try(&.release)
        @owned_buffers.try(&.each(&.release))
        AlignedLibC.free(@buffer_ptrs.as(Void*)) unless @buffer_ptrs.null?
        AlignedLibC.free(@child_ptrs.as(Void*)) unless @child_ptrs.null?
        AlignedLibC.free(@child_structs.as(Void*)) unless @child_structs.null?
        AlignedLibC.free(@dictionary_struct.as(Void*)) unless @dictionary_struct.null?
      end
    end

    # Holds allocated C strings, metadata, dictionary, and child arrays for an exported `ArrowSchema`.
    # When `arena_ptr` is non-null, child structs, child pointers, and simple leaf field names
    # are packed into a single contiguous off-GC allocation. It starts with a reference count
    # held by the parent and every leaf child, because consumers may move children out and
    # keep them after releasing the parent.
    private class SchemaExportPin
      getter format_cstr : Pointer(UInt8)
      getter name_cstr : Pointer(UInt8)
      getter metadata_buf : Pointer(UInt8)
      getter child_ptrs : Pointer(ArrowCABI::ArrowSchema*)
      getter child_structs : Pointer(ArrowCABI::ArrowSchema)
      getter child_count : Int32
      getter dictionary_struct : Pointer(ArrowCABI::ArrowSchema)
      getter arena_ptr : Pointer(UInt8)
      getter? has_releasable_children : Bool

      def initialize(
        @format_cstr : Pointer(UInt8) = Pointer(UInt8).null,
        @name_cstr : Pointer(UInt8) = Pointer(UInt8).null,
        @metadata_buf : Pointer(UInt8) = Pointer(UInt8).null,
        @child_ptrs : Pointer(ArrowCABI::ArrowSchema*) = Pointer(ArrowCABI::ArrowSchema*).null,
        @child_structs : Pointer(ArrowCABI::ArrowSchema) = Pointer(ArrowCABI::ArrowSchema).null,
        @child_count : Int32 = 0,
        @dictionary_struct : Pointer(ArrowCABI::ArrowSchema) = Pointer(ArrowCABI::ArrowSchema).null,
        @arena_ptr : Pointer(UInt8) = Pointer(UInt8).null,
        @has_releasable_children : Bool = true,
      )
      end

      def release_all : Nil
        AlignedLibC.free(@format_cstr.as(Void*)) unless @format_cstr.null?
        AlignedLibC.free(@name_cstr.as(Void*)) unless @name_cstr.null?
        AlignedLibC.free(@metadata_buf.as(Void*)) unless @metadata_buf.null?
        if !@arena_ptr.null?
          @child_count.times do |i|
            child = @child_structs + i
            CDataInterface.release_schema_leaf_cb(child) if child.value.private_data == @arena_ptr.as(Void*)
          end
          CDataInterface.unref_schema_arena(@arena_ptr)
        else
          AlignedLibC.free(@child_ptrs.as(Void*)) unless @child_ptrs.null?
          AlignedLibC.free(@child_structs.as(Void*)) unless @child_structs.null?
        end
        AlignedLibC.free(@dictionary_struct.as(Void*)) unless @dictionary_struct.null?
      end
    end

    # Holds state for an exported `ArrowArrayStream`.
    private class StreamExportPin
      getter schema : Schema
      getter pool : MemoryPool
      getter strings : StringLayout
      getter last_error_cstr : Pointer(UInt8)

      @batches : Array(RecordBatch)?
      @batch_index : Int32 = 0
      @producer : Proc(RecordBatch?)?

      def initialize(
        @schema : Schema,
        @pool : MemoryPool,
        @strings : StringLayout,
        @batches : Array(RecordBatch)? = nil,
        @producer : Proc(RecordBatch?)? = nil,
      )
        @last_error_cstr = Pointer(UInt8).null
      end

      def pop_next_batch : RecordBatch?
        if batches = @batches
          return nil if @batch_index >= batches.size
          b = batches[@batch_index]
          @batch_index += 1
          b
        elsif prod = @producer
          prod.call
        else
          nil
        end
      end

      def set_error(cstr : Pointer(UInt8)) : Nil
        AlignedLibC.free(@last_error_cstr.as(Void*)) unless @last_error_cstr.null?
        @last_error_cstr = cstr
      end

      def clear_error : Nil
        unless @last_error_cstr.null?
          AlignedLibC.free(@last_error_cstr.as(Void*))
          @last_error_cstr = Pointer(UInt8).null
        end
      end

      def release_all : Nil
        if batches = @batches
          while @batch_index < batches.size
            batches[@batch_index].release
            @batch_index += 1
          end
          @batches = nil
        end
        @producer = nil
        clear_error
      end
    end

    @@pin_mutex = Sync::Mutex.new
    @@next_pin_id = Atomic(UInt64).new(1_u64)
    @@array_pins = {} of UInt64 => ArrayExportPin
    @@schema_pins = {} of UInt64 => SchemaExportPin
    @@stream_pins = {} of UInt64 => StreamExportPin
    @@stream_wire_schemas = {} of Tuple(UInt64, UInt64) => Array(WireFieldInfo)

    @@array_release_cb : (ArrowCABI::ArrowArray* -> Void) = ->(ptr : ArrowCABI::ArrowArray*) { CDataInterface.release_array_cb(ptr) }
    @@schema_release_cb : (ArrowCABI::ArrowSchema* -> Void) = ->(ptr : ArrowCABI::ArrowSchema*) { CDataInterface.release_schema_cb(ptr) }
    @@schema_leaf_release_cb : (ArrowCABI::ArrowSchema* -> Void) = ->(ptr : ArrowCABI::ArrowSchema*) { CDataInterface.release_schema_leaf_cb(ptr) }

    # Bytes reserved for the reference count at the start of a schema arena.
    private SCHEMA_ARENA_HEADER = 16_i64

    private enum PinKind : UInt8
      Array
      Schema
      Stream
      Import
    end

    # A release requested by a finalizer or by a thread unknown to Crystal, kept outside
    # the GC heap.
    private struct DeferredRelease
      getter kind : PinKind
      # Zero for an import, whose `ForeignOwner` starts with this struct.
      getter pin_id : UInt64
      getter next_address : UInt64

      def initialize(@kind : PinKind, @pin_id : UInt64, @next_address : UInt64)
      end
    end

    # Address of the newest `DeferredRelease`, or 0.
    @@deferred_releases = Atomic(UInt64).new(0_u64)
    # Held while performing them, so that others can wait until all are done.
    @@drain_lock = Sync::Mutex.new(:reentrant)

    # Returns the total number of live exported schema, array, and stream pins
    # currently awaiting C `release` callbacks.
    def live_export_pins : Int32
      settle_deferred_releases
      @@pin_mutex.synchronize { @@array_pins.size + @@schema_pins.size + @@stream_pins.size }
    end

    # Deterministically releases all outstanding array, schema, and stream export pins.
    #
    # **Safety contract:**
    # Only call `release_all_pins` when NO external C consumer still holds or reads
    # buffer/string/child pointers from any previously exported `ArrowArray`,
    # `ArrowSchema`, or `ArrowArrayStream` (for example, during process shutdown or
    # test teardown). Dereferencing exported data buffers after `release_all_pins`
    # causes use-after-free.
    #
    # Subsequent invocations of `release_array`/`release_schema`/`release_stream` on
    # previously exported C structs remain safe no-ops because pin lookup returns `nil`.
    def release_all_pins : Int32
      settle_deferred_releases
      array_pins = [] of ArrayExportPin
      schema_pins = [] of SchemaExportPin
      stream_pins = [] of StreamExportPin
      @@pin_mutex.synchronize do
        array_pins = @@array_pins.values
        @@array_pins.clear
        schema_pins = @@schema_pins.values
        @@schema_pins.clear
        stream_pins = @@stream_pins.values
        @@stream_pins.clear
        @@stream_wire_schemas.clear
      end

      count = 0
      array_pins.each do |pin|
        pin.release_all
        count += 1
      end
      schema_pins.each do |pin|
        pin.release_all
        count += 1
      end
      stream_pins.each do |pin|
        pin.release_all
        count += 1
      end
      count
    end

    # ------------------------------------------------------------------
    # Format Strings
    # ------------------------------------------------------------------
    # Returns the Arrow C Data Interface format string (e.g. `"l"`, `"vu"`, `"d:18,2"`, `"+s"`) for `dt`.
    def format_for(dt : DataType) : String
      case dt.kind
      when .null?        then "n"
      when .boolean?     then "b"
      when .int8?        then "c"
      when .int16?       then "s"
      when .int32?       then "i"
      when .int64?       then "l"
      when .uint8?       then "C"
      when .uint16?      then "S"
      when .uint32?      then "I"
      when .uint64?      then "L"
      when .float32?     then "f"
      when .float64?     then "g"
      when .utf8_view?   then "vu"
      when .binary_view? then "vz"
      when .float16?     then "e"
      when .date32?      then "tdD"
      when .date64?      then "tdm"
      when .time32?, .time64?
        "tt#{unit_letter(dt)}"
      when .timestamp?
        "ts#{unit_letter(dt)}:#{dt.timezone}"
      when .duration?
        "tD#{unit_letter(dt)}"
      when .decimal128?
        "d:#{dt.decimal_precision},#{dt.decimal_scale}"
      when .decimal32?, .decimal64?, .decimal256?
        "d:#{dt.decimal_precision},#{dt.decimal_scale},#{dt.primitive_byte_width.not_nil! * 8}"
      when .fixed_size_binary? then "w:#{dt.fixed_byte_width}"
      when .interval?
        case (dt.interval_unit || IntervalUnit::MonthDayNano)
        when .year_month?     then "tiM"
        when .day_time?       then "tiD"
        when .month_day_nano? then "tin"
        else                       "tin"
        end
      when .list?            then "+l"
      when .list_view?       then "+vl"
      when .fixed_size_list? then "+w:#{dt.fixed_list_size}"
      when .struct?          then "+s"
      when .map?             then "+m"
      when .run_end_encoded? then "+r"
      when .union?
        "+#{dt.union_mode.try(&.dense?) ? "ud" : "us"}:#{dt.union_type_ids.try(&.join(','))}"
      when .dictionary?
        format_for(dt.dict_index_type)
      else
        raise UnsupportedError.new("Arrow C Data Interface format unsupported for #{dt}")
      end
    end

    private def unit_letter(dt : DataType) : Char
      case dt.time_unit || TimeUnit::Nanosecond
      in .second?      then 's'
      in .millisecond? then 'm'
      in .microsecond? then 'u'
      in .nanosecond?  then 'n'
      end
    end

    private def unit_from_format(fmt : String) : TimeUnit
      case fmt.byte_at(2)
      when 's'.ord then TimeUnit::Second
      when 'm'.ord then TimeUnit::Millisecond
      when 'u'.ord then TimeUnit::Microsecond
      when 'n'.ord then TimeUnit::Nanosecond
      else              raise UnsupportedError.new("Unknown time unit in Arrow format #{fmt.inspect}")
      end
    end

    # Parses the format string of a type without children into its `Arrow::DataType`.
    # Raises `UnsupportedError` for formats of nested types, which need their children.
    def data_type_from_format(fmt : String) : DataType
      case fmt
      when "n"            then DataType.null
      when "b"            then DataType.boolean
      when "c"            then DataType.int8
      when "s"            then DataType.int16
      when "i"            then DataType.int32
      when "l"            then DataType.int64
      when "C"            then DataType.uint8
      when "S"            then DataType.uint16
      when "I"            then DataType.uint32
      when "L"            then DataType.uint64
      when "f"            then DataType.float32
      when "g"            then DataType.float64
      when "e"            then DataType.float16
      when "vu", "u", "U" then DataType.utf8_view
      when "vz", "z", "Z" then DataType.binary_view
      when "tdD"          then DataType.date32
      when "tdm"          then DataType.date64
      when "tiM"          then DataType.interval(IntervalUnit::YearMonth)
      when "tiD"          then DataType.interval(IntervalUnit::DayTime)
      when "tin"          then DataType.interval(IntervalUnit::MonthDayNano)
      else
        if fmt.starts_with?("ts") && fmt.bytesize >= 4 && fmt.byte_at(3) == ':'.ord
          DataType.timestamp(unit_from_format(fmt), fmt.bytesize > 4 ? fmt.byte_slice(4) : nil)
        elsif fmt.starts_with?("tt") && fmt.bytesize == 3
          DataType.time(unit_from_format(fmt))
        elsif fmt.starts_with?("tD") && fmt.bytesize == 3
          DataType.duration(unit_from_format(fmt))
        elsif fmt.starts_with?("d:")
          decimal_from_format(fmt)
        elsif fmt.starts_with?("w:")
          width = fmt.byte_slice(2).to_i32?
          raise UnsupportedError.new("Invalid Arrow FixedSizeBinary format #{fmt.inspect}") if width.nil? || width < 0
          DataType.fixed_size_binary(width)
        else
          raise UnsupportedError.new("Unsupported Arrow C Data Interface format #{fmt.inspect}")
        end
      end
    end

    private def decimal_from_format(fmt : String) : DataType
      parts = fmt.byte_slice(2).split(',').map(&.to_i32?)
      precision, scale, width = parts[0]?, parts[1]?, parts.size == 2 ? 128 : parts[2]?
      if precision && scale && parts.size <= 3
        begin
          case width
          when  32 then return DataType.decimal32(precision, scale)
          when  64 then return DataType.decimal64(precision, scale)
          when 128 then return DataType.decimal128(precision, scale)
          when 256 then return DataType.decimal256(precision, scale)
          end
        rescue ex : ::ArgumentError
          raise SchemaError.new("Invalid Arrow decimal format #{fmt.inspect}: #{ex.message}", cause: ex)
        end
      end
      raise UnsupportedError.new("Unsupported Arrow decimal format #{fmt.inspect}")
    end

    # ------------------------------------------------------------------
    # Field / Schema Metadata Encoding & Decoding
    # (Official Arrow C Data Interface binary format:
    #  int32 num_pairs, then num_pairs x [int32 klen, kbytes, int32 vlen, vbytes])
    # ------------------------------------------------------------------
    # Encodes key-value field/schema metadata into the Arrow C Data Interface
    # binary length-prefixed format (returns a null pointer when `metadata` is empty or `nil`).
    def encode_metadata(metadata : Hash(String, String)?) : Pointer(UInt8)
      return Pointer(UInt8).null if metadata.nil? || metadata.empty?

      total_bytes = 4_i64
      metadata.each do |k, v|
        total_bytes += 4_i64 + k.bytesize + 4_i64 + v.bytesize
      end

      raw = Pointer(Void).null
      rc = AlignedLibC.posix_memalign(pointerof(raw), 8_u64, Math.max(8_i64, total_bytes).to_u64)
      raise Error.new("posix_memalign failed for metadata buffer") unless rc == 0

      ptr = raw.as(Pointer(UInt8))
      pos = 0_i64
      num_pairs = metadata.size.to_i32
      Intrinsics.memcpy((ptr + pos).as(Void*), pointerof(num_pairs).as(Void*), 4_u64, false)
      pos += 4

      metadata.each do |k, v|
        klen = k.bytesize.to_i32
        Intrinsics.memcpy((ptr + pos).as(Void*), pointerof(klen).as(Void*), 4_u64, false)
        pos += 4
        if klen > 0
          AlignedLibC.memcpy((ptr + pos).as(Void*), k.to_unsafe.as(Void*), klen.to_u64)
          pos += klen
        end

        vlen = v.bytesize.to_i32
        Intrinsics.memcpy((ptr + pos).as(Void*), pointerof(vlen).as(Void*), 4_u64, false)
        pos += 4
        if vlen > 0
          AlignedLibC.memcpy((ptr + pos).as(Void*), v.to_unsafe.as(Void*), vlen.to_u64)
          pos += vlen
        end
      end
      ptr
    end

    # Decodes an Arrow C Data Interface binary metadata buffer into a `Hash(String, String)`,
    # returning `nil` for a null pointer or empty metadata.
    def decode_metadata(ptr : LibC::Char*) : Hash(String, String)?
      return nil if ptr.null?

      raw = ptr.as(Pointer(UInt8))
      num_pairs = 0_i32
      Intrinsics.memcpy(pointerof(num_pairs).as(Void*), raw.as(Void*), 4_u64, false)
      raise SchemaError.new("Invalid Arrow metadata pair count: #{num_pairs}") if num_pairs < 0
      return nil if num_pairs == 0

      result = {} of String => String
      pos = 4_i64
      num_pairs.times do
        klen = 0_i32
        Intrinsics.memcpy(pointerof(klen).as(Void*), (raw + pos).as(Void*), 4_u64, false)
        raise SchemaError.new("Negative Arrow metadata key length: #{klen}") if klen < 0
        pos += 4
        key = klen > 0 ? String.new(raw + pos, klen) : ""
        pos += klen

        vlen = 0_i32
        Intrinsics.memcpy(pointerof(vlen).as(Void*), (raw + pos).as(Void*), 4_u64, false)
        raise SchemaError.new("Negative Arrow metadata value length: #{vlen}") if vlen < 0
        pos += 4
        val = vlen > 0 ? String.new(raw + pos, vlen) : ""
        pos += vlen

        result[key] = val
      end
      result
    end

    # Returns a static compile-time null-terminated C string pointer for constant
    # Arrow C Data Interface format strings, or `nil` for parameterized types.
    @[AlwaysInline]
    private def static_format_cstr(dt : DataType, strings : StringLayout) : Pointer(UInt8)?
      case dt.kind
      when .null?    then "n".to_unsafe
      when .boolean? then "b".to_unsafe
      when .int8?    then "c".to_unsafe
      when .int16?   then "s".to_unsafe
      when .int32?   then "i".to_unsafe
      when .int64?   then "l".to_unsafe
      when .uint8?   then "C".to_unsafe
      when .uint16?  then "S".to_unsafe
      when .uint32?  then "I".to_unsafe
      when .uint64?  then "L".to_unsafe
      when .float32? then "f".to_unsafe
      when .float64? then "g".to_unsafe
      when .utf8_view?
        case strings
        in .views?         then "vu".to_unsafe
        in .offsets?       then "u".to_unsafe
        in .large_offsets? then "U".to_unsafe
        end
      when .binary_view?
        case strings
        in .views?         then "vz".to_unsafe
        in .offsets?       then "z".to_unsafe
        in .large_offsets? then "Z".to_unsafe
        end
      when .float16? then "e".to_unsafe
      when .date32?  then "tdD".to_unsafe
      when .date64?  then "tdm".to_unsafe
      when .interval?
        case (dt.interval_unit || IntervalUnit::MonthDayNano)
        when .year_month?     then "tiM".to_unsafe
        when .day_time?       then "tiD".to_unsafe
        when .month_day_nano? then "tin".to_unsafe
        else                       "tin".to_unsafe
        end
      when .list?            then "+l".to_unsafe
      when .list_view?       then "+vl".to_unsafe
      when .struct?          then "+s".to_unsafe
      when .map?             then "+m".to_unsafe
      when .run_end_encoded? then "+r".to_unsafe
      else
        nil
      end
    end

    # Parses a C format string directly from its null-terminated bytes without
    # allocating a Crystal `String` for standard fixed/view/nested types.
    @[AlwaysInline]
    private def parse_format_cstr(c_fmt : LibC::Char*) : {DataType, WireLayout}
      p = c_fmt.as(Pointer(UInt8))
      b0 = p[0]
      if b0 != 0_u8 && p[1] == 0_u8
        case b0
        when 'n'.ord.to_u8 then return {DataType.null, WireLayout::Default}
        when 'b'.ord.to_u8 then return {DataType.boolean, WireLayout::Default}
        when 'c'.ord.to_u8 then return {DataType.int8, WireLayout::Default}
        when 's'.ord.to_u8 then return {DataType.int16, WireLayout::Default}
        when 'i'.ord.to_u8 then return {DataType.int32, WireLayout::Default}
        when 'l'.ord.to_u8 then return {DataType.int64, WireLayout::Default}
        when 'C'.ord.to_u8 then return {DataType.uint8, WireLayout::Default}
        when 'S'.ord.to_u8 then return {DataType.uint16, WireLayout::Default}
        when 'I'.ord.to_u8 then return {DataType.uint32, WireLayout::Default}
        when 'L'.ord.to_u8 then return {DataType.uint64, WireLayout::Default}
        when 'f'.ord.to_u8 then return {DataType.float32, WireLayout::Default}
        when 'g'.ord.to_u8 then return {DataType.float64, WireLayout::Default}
        when 'e'.ord.to_u8 then return {DataType.float16, WireLayout::Default}
        when 'u'.ord.to_u8 then return {DataType.utf8_view, WireLayout::Utf8}
        when 'U'.ord.to_u8 then return {DataType.utf8_view, WireLayout::LargeUtf8}
        when 'z'.ord.to_u8 then return {DataType.binary_view, WireLayout::Binary}
        when 'Z'.ord.to_u8 then return {DataType.binary_view, WireLayout::LargeBinary}
        end
      elsif b0 == 'v'.ord.to_u8 && p[2] == 0_u8
        if p[1] == 'u'.ord.to_u8
          return {DataType.utf8_view, WireLayout::Default}
        elsif p[1] == 'z'.ord.to_u8
          return {DataType.binary_view, WireLayout::Default}
        end
      elsif b0 == 't'.ord.to_u8 && p[1] == 'd'.ord.to_u8 && p[2] == 'D'.ord.to_u8 && p[3] == 0_u8
        return {DataType.date32, WireLayout::Default}
      elsif b0 == 't'.ord.to_u8 && p[1] == 'i'.ord.to_u8 && p[3] == 0_u8
        case p[2]
        when 'M'.ord.to_u8 then return {DataType.interval(IntervalUnit::YearMonth), WireLayout::Default}
        when 'D'.ord.to_u8 then return {DataType.interval(IntervalUnit::DayTime), WireLayout::Default}
        when 'n'.ord.to_u8 then return {DataType.interval(IntervalUnit::MonthDayNano), WireLayout::Default}
        end
      end
      fmt = String.new(c_fmt)
      {data_type_from_format(fmt), WireLayout::Default}
    end

    # ------------------------------------------------------------------
    # Schema Export & Import
    # ------------------------------------------------------------------
    # Exports a single `Arrow::Field` as a C ABI `ArrowCABI::ArrowSchema`.
    # Caller must invoke `release_schema` once finished.
    #
    # The array has to be exported with the same layout for `strings`.
    def export_field(field : Field, *, strings : StringLayout = StringLayout::Views) : ArrowCABI::ArrowSchema
      dt = field.data_type
      static_fmt = static_format_cstr(dt, strings)
      fmt_ptr = Pointer(UInt8).null
      owned_fmt_ptr = Pointer(UInt8).null
      name_ptr = Pointer(UInt8).null
      owned_name_ptr = Pointer(UInt8).null
      meta_ptr = Pointer(UInt8).null
      child_structs = Pointer(ArrowCABI::ArrowSchema).null
      child_ptrs = Pointer(ArrowCABI::ArrowSchema*).null
      dict_struct = Pointer(ArrowCABI::ArrowSchema).null
      n_children = 0
      exported = 0
      dict_exported = false

      flags = field.nullable? ? ArrowCABI::ARROW_FLAG_NULLABLE : 0_i64
      flags |= ArrowCABI::ARROW_FLAG_MAP_KEYS_SORTED if dt.map? && dt.keys_sorted?
      flags |= ArrowCABI::ARROW_FLAG_DICTIONARY_ORDERED if dt.dictionary? && dt.keys_sorted?

      pin_id = begin
        if sf = static_fmt
          fmt_ptr = sf
        else
          owned_fmt_ptr = dup_cstr(format_for(dt))
          fmt_ptr = owned_fmt_ptr
        end

        if field.name.empty?
          name_ptr = "".to_unsafe
        else
          owned_name_ptr = dup_cstr(field.name)
          name_ptr = owned_name_ptr
        end

        meta_ptr = encode_metadata(field.metadata)

        if dt.dictionary?
          dict_struct = alloc_c_array(ArrowCABI::ArrowSchema, 1)
          dict_struct[0] = export_field(Field.new("", dt.dict_value_type, nullable: true), strings: strings)
          dict_exported = true
        elsif children = exported_children(dt)
          n_children = children.size
          child_structs = alloc_c_array(ArrowCABI::ArrowSchema, n_children)
          child_ptrs = alloc_c_array(Pointer(ArrowCABI::ArrowSchema), n_children)
          children.each_with_index do |child, i|
            child_structs[i] = export_field(child, strings: strings)
            child_ptrs[i] = child_structs + i
            exported = i + 1
          end
        end

        register_schema_pin(
          SchemaExportPin.new(owned_fmt_ptr, owned_name_ptr, meta_ptr, child_ptrs, child_structs, n_children, dict_struct)
        )
      rescue ex
        exported.times { |i| release_schema(child_structs + i) }
        release_schema(dict_struct) if dict_exported
        AlignedLibC.free(owned_fmt_ptr.as(Void*)) unless owned_fmt_ptr.null?
        AlignedLibC.free(owned_name_ptr.as(Void*)) unless owned_name_ptr.null?
        AlignedLibC.free(meta_ptr.as(Void*)) unless meta_ptr.null?
        AlignedLibC.free(child_ptrs.as(Void*)) unless child_ptrs.null?
        AlignedLibC.free(child_structs.as(Void*)) unless child_structs.null?
        AlignedLibC.free(dict_struct.as(Void*)) unless dict_struct.null?
        raise ex
      end

      s = ArrowCABI::ArrowSchema.new
      s.format = fmt_ptr.as(LibC::Char*)
      s.name = name_ptr.as(LibC::Char*)
      s.metadata = meta_ptr.as(LibC::Char*)
      s.flags = flags
      s.n_children = n_children.to_i64
      s.children = child_ptrs
      s.dictionary = dict_struct
      s.release = @@schema_release_cb
      s.private_data = Pointer(Void).new(pin_id)
      s
    end

    # Exports an `Arrow::Schema` as a top-level `"+s"` struct `ArrowCABI::ArrowSchema`.
    # Caller must invoke `release_schema` once finished.
    #
    # Batches have to be exported with the same layout for `strings`.
    def export_schema(schema : Schema, *, strings : StringLayout = StringLayout::Views) : ArrowCABI::ArrowSchema
      n = schema.size
      fields_ptr = schema.fields.to_unsafe
      meta_ptr = Pointer(UInt8).null
      arena_ptr = Pointer(UInt8).null
      child_structs = Pointer(ArrowCABI::ArrowSchema).null
      child_ptrs = Pointer(ArrowCABI::ArrowSchema*).null
      exported_children = 0
      has_complex_children = false

      # Calculate single contiguous arena size:
      # [reference count][child_structs: n * sizeof(ArrowSchema)][child_ptrs: n * sizeof(ArrowSchema*)][leaf names...]
      structs_bytes = n.to_i64 * sizeof(ArrowCABI::ArrowSchema).to_i64
      ptrs_bytes = n.to_i64 * sizeof(Pointer(ArrowCABI::ArrowSchema)).to_i64
      names_bytes = 0_i64
      leaf_children = 0
      i = 0
      while i < n
        f = fields_ptr[i]
        dt = f.data_type
        if !dt.nested? && f.metadata.nil? && !static_format_cstr(dt, strings).nil?
          names_bytes &+= f.name.bytesize.to_i64 + 1_i64
          leaf_children &+= 1
        else
          has_complex_children = true
        end
        i &+= 1
      end

      total_arena = n == 0 ? 0_i64 : SCHEMA_ARENA_HEADER + structs_bytes + ptrs_bytes + names_bytes
      pin_id = begin
        meta_ptr = encode_metadata(schema.metadata)
        if total_arena > 0
          raw_arena = LibC.malloc(total_arena.to_u64)
          raise Error.new("malloc failed for ArrowSchema arena") if raw_arena.null?
          arena_ptr = raw_arena.as(Pointer(UInt8))
          arena_ptr.as(Pointer(Atomic(Int32))).value = Atomic(Int32).new(1 + leaf_children)
          child_structs = (arena_ptr + SCHEMA_ARENA_HEADER).as(Pointer(ArrowCABI::ArrowSchema))
          child_ptrs = (arena_ptr + SCHEMA_ARENA_HEADER + structs_bytes).as(Pointer(ArrowCABI::ArrowSchema*))
          name_cursor = arena_ptr + SCHEMA_ARENA_HEADER + structs_bytes + ptrs_bytes

          i = 0
          while i < n
            f = fields_ptr[i]
            dt = f.data_type
            sf = (!dt.nested? && f.metadata.nil?) ? static_format_cstr(dt, strings) : nil
            if sf
              fname = f.name
              flen = fname.bytesize
              if flen > 0
                AlignedLibC.memcpy(name_cursor.as(Void*), fname.to_unsafe.as(Void*), flen.to_u64)
              end
              name_cursor[flen] = 0_u8
              cs = ArrowCABI::ArrowSchema.new
              cs.format = sf.as(LibC::Char*)
              cs.name = name_cursor.as(LibC::Char*)
              cs.metadata = Pointer(LibC::Char).null
              cs.flags = f.nullable? ? ArrowCABI::ARROW_FLAG_NULLABLE : 0_i64
              cs.n_children = 0_i64
              cs.children = Pointer(ArrowCABI::ArrowSchema*).null
              cs.dictionary = Pointer(ArrowCABI::ArrowSchema).null
              cs.release = @@schema_leaf_release_cb
              cs.private_data = arena_ptr.as(Void*)
              child_structs[i] = cs
              name_cursor += flen + 1
            else
              child_structs[i] = export_field(f, strings: strings)
            end
            child_ptrs[i] = child_structs + i
            exported_children = i + 1
            i &+= 1
          end
        end

        register_schema_pin(
          SchemaExportPin.new(
            metadata_buf: meta_ptr,
            child_ptrs: child_ptrs,
            child_structs: child_structs,
            child_count: n,
            arena_ptr: arena_ptr,
            has_releasable_children: has_complex_children,
          )
        )
      rescue ex
        if has_complex_children
          exported_children.times do |ci|
            child = child_structs + ci
            release_schema(child) unless child.value.private_data == arena_ptr.as(Void*)
          end
        end
        AlignedLibC.free(meta_ptr.as(Void*)) unless meta_ptr.null?
        AlignedLibC.free(arena_ptr.as(Void*)) unless arena_ptr.null?
        raise ex
      end

      s = ArrowCABI::ArrowSchema.new
      s.format = "+s".to_unsafe.as(LibC::Char*)
      s.name = "".to_unsafe.as(LibC::Char*)
      s.metadata = meta_ptr.as(LibC::Char*)
      s.flags = 0_i64
      s.n_children = n.to_i64
      s.children = child_ptrs
      s.dictionary = Pointer(ArrowCABI::ArrowSchema).null
      s.release = @@schema_release_cb
      s.private_data = Pointer(Void).new(pin_id)
      s
    end

    # Imports a single `ArrowCABI::ArrowSchema*` into an `Arrow::Field`.
    def import_field(c_schema : Pointer(ArrowCABI::ArrowSchema), fallback_name : String = "") : Field
      field, _ = import_field_with_wire(c_schema, fallback_name)
      field
    end

    # Imports a top-level `"+s"` struct `ArrowCABI::ArrowSchema*` into an `Arrow::Schema`.
    def import_schema(c_schema : Pointer(ArrowCABI::ArrowSchema)) : Schema
      raise SchemaError.new("Null ArrowSchema pointer") if c_schema.null?
      cs = c_schema.value
      raise SchemaError.new("ArrowSchema has null format pointer") if cs.format.null?
      fp = cs.format.as(Pointer(UInt8))
      unless fp[0] == '+'.ord.to_u8 && fp[1] == 's'.ord.to_u8 && fp[2] == 0_u8
        raise SchemaError.new("Expected Arrow struct schema ('+s'), got #{String.new(cs.format).inspect}")
      end
      if cs.n_children < 0 || cs.n_children > Int32::MAX
        raise SchemaError.new("Invalid ArrowSchema n_children: #{cs.n_children}")
      end

      n = cs.n_children.to_i32
      raise SchemaError.new("ArrowSchema has null children pointer for #{n} children") if n > 0 && cs.children.null?
      children = cs.children
      fields = Array(Field).new(n)
      i = 0
      while i < n
        child_ptr = children[i]
        raise SchemaError.new("ArrowSchema child #{i} is null") if child_ptr.null?
        fields << import_field_fast(child_ptr, i)
        i &+= 1
      end
      metadata = decode_metadata(cs.metadata)
      Schema.new(owned_fields: fields, metadata: metadata)
    end

    # Invokes the C `release` callback on `c_schema` if non-null and unreleased.
    def release_schema(c_schema : Pointer(ArrowCABI::ArrowSchema)) : Nil
      return if c_schema.null?
      cb = c_schema.value.release
      return if cb.pointer.null?
      cb.call(c_schema)
    end

    # ------------------------------------------------------------------
    # Array & RecordBatch Zero-Copy Export / Import
    # ------------------------------------------------------------------
    # Exports a single `ColumnArray` as a zero-copy `ArrowCABI::ArrowArray`.
    # Caller must invoke `release_array` once finished.
    #
    # Strings and binary values are copied unless `strings` is `StringLayout::Views`; more
    # than 2 GiB of them in one array raise `OverflowError` with `StringLayout::Offsets`.
    def export_array(array : ColumnArray, pool : MemoryPool? = nil, *, strings : StringLayout = StringLayout::Views) : ArrowCABI::ArrowArray
      if array.is_a?(ConstantArray)
        target_pool = pool || infer_array_pool(array.value) || MemoryPool.default
        materialized = Kernels.materialize_constant(array, target_pool)
        begin
          return export_array(materialized, target_pool, strings: strings)
        ensure
          materialized.release
        end
      end

      retained = array.retain
      arr = ArrowCABI::ArrowArray.new
      arr.length = retained.length.to_i64
      # Consumers expect no nulls of unions and runs besides those of the children.
      arr.null_count = array.is_a?(UnionArray) || array.is_a?(RunEndEncodedArray) ? 0_i64 : retained.null_count.to_i64
      arr.offset = 0_i64
      arr.n_children = 0_i64
      arr.children = Pointer(ArrowCABI::ArrowArray*).null
      arr.dictionary = Pointer(ArrowCABI::ArrowArray).null

      bufs = Pointer(Void*).null
      child_structs = Pointer(ArrowCABI::ArrowArray).null
      child_ptrs = Pointer(ArrowCABI::ArrowArray*).null
      dict_struct = Pointer(ArrowCABI::ArrowArray).null
      n_children = 0
      exported_children = 0
      dict_exported = false
      children : Array(ColumnArray)? = nil
      owned_buffers : Array(AlignedBuffer)? = nil

      pin_id = begin
        case retained
        when NullColumnArray
          arr.n_buffers = 0_i64
          arr.buffers = Pointer(Void*).null
        when PrimitiveArray, FixedSizeBinaryArray
          width = retained.data_type.fixed_size || retained.data_type.primitive_byte_width || raise TypeError.new("#{retained.data_type} has no fixed width")
          bufs, owned_buffers = export_fixed_width_buffers(retained.values, retained.validity, width.to_i64, pointerof(arr))
        when Decimal128Array
          bufs, owned_buffers = export_fixed_width_buffers(retained.values, retained.validity, Decimal128Array::BYTE_WIDTH.to_i64, pointerof(arr))
        when IntervalArray
          bufs, owned_buffers = export_fixed_width_buffers(retained.values, retained.validity, retained.byte_width.to_i64, pointerof(arr))
        when BooleanArray
          bufs = alloc_c_array(Pointer(Void), 2)
          if v = retained.validity
            if v.bit_offset == retained.values.bit_offset
              bufs[0] = v.buffer.data_ptr.as(Void*)
              bufs[1] = retained.values.buffer.data_ptr.as(Void*)
              arr.offset = retained.values.bit_offset.to_i64
            else
              ob = [] of AlignedBuffer
              repacked_valid = repack_bitmap_to_zero_offset(v)
              ob << repacked_valid
              repacked_vals = repack_bitmap_to_zero_offset(retained.values)
              ob << repacked_vals
              owned_buffers = ob
              bufs[0] = repacked_valid.data_ptr.as(Void*)
              bufs[1] = repacked_vals.data_ptr.as(Void*)
              arr.offset = 0_i64
            end
          else
            bufs[0] = Pointer(Void).null
            bufs[1] = retained.values.buffer.data_ptr.as(Void*)
            arr.offset = retained.values.bit_offset.to_i64
          end
          arr.n_buffers = 2_i64
          arr.buffers = bufs
        when Utf8ViewArray, BinaryViewArray
          case strings
          in .views?
            owned_buffers = ob = [] of AlignedBuffer
            bufs = export_view_buffers(retained, pointerof(arr), ob)
          in .offsets?
            bufs, owned_buffers = export_offset_buffers(retained, Int32, pool || retained.views.pool, pointerof(arr))
          in .large_offsets?
            bufs, owned_buffers = export_offset_buffers(retained, Int64, pool || retained.views.pool, pointerof(arr))
          end
        when ListArray
          bufs, owned_buffers = export_offset_list_buffers(retained.offsets, retained.offset, retained.validity, pointerof(arr))
          children = [retained.values] of ColumnArray
        when MapArray
          bufs, owned_buffers = export_offset_list_buffers(retained.offsets, retained.offset, retained.validity, pointerof(arr))
          children = [retained.entries] of ColumnArray
        when StructArray
          bufs, owned_buffers = export_validity_buffer(retained.validity, pointerof(arr))
          children = retained.children
        when FixedSizeListArray
          bufs, owned_buffers = export_validity_buffer(retained.validity, pointerof(arr))
          children = [retained.values] of ColumnArray
        when ListViewArray
          bufs, owned_buffers = export_list_view_buffers(retained, pointerof(arr))
          children = [retained.values] of ColumnArray
        when UnionArray
          bufs = export_union_buffers(retained, pointerof(arr))
          children = retained.children
        when RunEndEncodedArray
          arr.offset = retained.offset.to_i64
          children = [retained.run_ends, retained.values] of ColumnArray
        when DictionaryArray
          if retained.data_type.dict_index_type.kind.int32?
            bufs, owned_buffers = export_fixed_width_buffers(retained.keys.values, retained.validity, 4_i64, pointerof(arr))
          else
            # Keys are Int32 in memory; the exported schema declares another index type.
            keys = cast_dictionary_keys(retained)
            begin
              bufs, owned_buffers = export_fixed_width_buffers(keys, retained.validity, 1_i64, pointerof(arr))
              (owned_buffers ||= [] of AlignedBuffer) << keys
            rescue ex
              keys.release
              raise ex
            end
          end
          dict_struct = alloc_c_array(ArrowCABI::ArrowArray, 1)
          dict_struct[0] = export_array(retained.values, pool, strings: strings)
          dict_exported = true
          arr.dictionary = dict_struct
        else
          raise UnsupportedError.new("Arrow C Data Interface export unsupported for #{array.class}")
        end

        if children
          n_children = children.size
          child_structs = alloc_c_array(ArrowCABI::ArrowArray, n_children)
          child_ptrs = alloc_c_array(Pointer(ArrowCABI::ArrowArray), n_children)
          children.each_with_index do |child, i|
            child_structs[i] = export_array(child, pool, strings: strings)
            child_ptrs[i] = child_structs + i
            exported_children = i + 1
          end
          arr.n_children = n_children.to_i64
          arr.children = child_ptrs
        end

        # Consumers size the buffers of an empty array as empty, so no offset may point into them.
        arr.offset = 0_i64 if arr.length == 0 && !retained.is_a?(ListArray) && !retained.is_a?(MapArray)

        register_array_pin(
          ArrayExportPin.new(
            retained,
            bufs,
            child_ptrs,
            child_structs,
            n_children,
            owned_buffers,
            dict_struct,
            arr.offset
          )
        )
      rescue ex
        exported_children.times { |i| release_array(child_structs + i) }
        release_array(dict_struct) if dict_exported
        retained.release
        owned_buffers.try(&.each(&.release))
        AlignedLibC.free(bufs.as(Void*)) unless bufs.null?
        AlignedLibC.free(child_ptrs.as(Void*)) unless child_ptrs.null?
        AlignedLibC.free(child_structs.as(Void*)) unless child_structs.null?
        AlignedLibC.free(dict_struct.as(Void*)) unless dict_struct.null?
        raise ex
      end

      arr.release = @@array_release_cb
      arr.private_data = Pointer(Void).new(pin_id)
      arr
    ensure
      Arrow.keep_alive(repacked_valid, repacked_vals)
    end

    # Exports a `RecordBatch` as a `{ArrowSchema, ArrowArray}` struct pair (zero-copy for dense batches!).
    #
    # `strings` is for consumers that do not know views, see `StringLayout`.
    def export_batch(
      raw_batch : RecordBatch,
      pool : MemoryPool = MemoryPool.default,
      *,
      strings : StringLayout = StringLayout::Views,
    ) : {ArrowCABI::ArrowSchema, ArrowCABI::ArrowArray}
      batch = raw_batch.filtered? ? Kernels.compact(raw_batch, pool) : raw_batch.retain
      c_schema = ArrowCABI::ArrowSchema.new
      schema_exported = false

      begin
        c_schema = export_schema(batch.schema, strings: strings)
        schema_exported = true
        c_array = export_batch_array(batch, pool, strings)
        {c_schema, c_array}
      rescue ex
        release_schema(pointerof(c_schema)) if schema_exported
        raise ex
      ensure
        batch.release
      end
    end

    # Imports a `{ArrowSchema*, ArrowArray*}` struct pair into an Arrow `RecordBatch`
    # copied into `pool`. (Does NOT release the caller's C structs; call `release_schema`/`release_array`.)
    #
    # With `move: true` the batch takes ownership of `c_array`, even if this raises, and
    # borrows its buffers instead of copying them. `c_array` is then marked as released.
    # Borrowed memory does not count towards the use of `pool`.
    def import_batch(
      c_schema : Pointer(ArrowCABI::ArrowSchema),
      c_array : Pointer(ArrowCABI::ArrowArray),
      pool : MemoryPool = MemoryPool.default,
      *,
      move : Bool = false,
    ) : RecordBatch
      importing(c_array, pool, move) do |array, source|
        schema, wire_cols = import_schema_with_wire(c_schema)
        import_batch_with_wire(schema, wire_cols, array, source)
      end
    end

    # Imports a struct `ArrowArray*` using a pre-imported Crystal `Schema`.
    # See `#import_batch` for `move`.
    def import_batch_with_schema(
      schema : Schema,
      c_array : Pointer(ArrowCABI::ArrowArray),
      pool : MemoryPool = MemoryPool.default,
      *,
      move : Bool = false,
    ) : RecordBatch
      importing(c_array, pool, move) do |array, source|
        import_batch_with_wire(schema, nil, array, source)
      end
    end

    # Schema-aware single-array import supporting standard Arrow `"u"`/`"U"`/`"z"`/`"Z"`
    # string/binary formats in addition to `"vu"`/`"vz"` views and all other Arrow types.
    # See `#import_batch` for `move`.
    def import_array(
      c_array : Pointer(ArrowCABI::ArrowArray),
      c_schema : Pointer(ArrowCABI::ArrowSchema),
      pool : MemoryPool = MemoryPool.default,
      *,
      move : Bool = false,
    ) : ColumnArray
      importing(c_array, pool, move) do |array, source|
        _, wire = import_field_with_wire(c_schema, "")
        checked(import_array_with_wire(array, wire.data_type, wire, source))
      end
    end

    # Imports an `ArrowArray*` given an explicit Crystal `DataType`.
    # See `#import_batch` for `move`.
    def import_array(
      c_array : Pointer(ArrowCABI::ArrowArray),
      dt : DataType,
      pool : MemoryPool = MemoryPool.default,
      *,
      move : Bool = false,
    ) : ColumnArray
      importing(c_array, pool, move) do |array, source|
        checked(import_array_with_wire(array, dt, nil, source))
      end
    end

    # Yields the array to import and where its buffers come from. When moving, the
    # producer keeps its memory until everything imported from it is released.
    private def importing(c_array : Pointer(ArrowCABI::ArrowArray), pool : MemoryPool, move : Bool, &)
      drain_deferred_releases
      return yield c_array, ImportSource.new(pool) unless move
      raise SchemaError.new("Null ArrowArray pointer") if c_array.null?
      raise SchemaError.new("Cannot move an ArrowArray that is already released") if c_array.value.release.pointer.null?

      owner = ForeignOwner.take(c_array)
      begin
        yield ForeignOwner.array(owner), ImportSource.new(pool, owner)
      ensure
        ForeignOwner.release(owner)
      end
    end

    # Invokes the C `release` callback on `c_array` if non-null and unreleased.
    def release_array(c_array : Pointer(ArrowCABI::ArrowArray)) : Nil
      return if c_array.null?
      cb = c_array.value.release
      return if cb.pointer.null?
      cb.call(c_array)
    end

    # ------------------------------------------------------------------
    # Arrow C Stream Interface (`ArrowArrayStream`)
    # ------------------------------------------------------------------

    # Exports a list of `RecordBatch`es as an `ArrowArrayStream`.
    # Retains all input batches so callers may release their handles immediately.
    #
    # `strings` is for consumers that do not know views, see `StringLayout`.
    #
    # A consumer may read the stream from any thread. Calls from a thread that Crystal
    # did not create are answered by one that it did, which stays around for later calls.
    def export_stream(
      schema : Schema,
      batches : Array(RecordBatch),
      pool : MemoryPool = MemoryPool.default,
      *,
      strings : StringLayout = StringLayout::Views,
    ) : ArrowCABI::ArrowArrayStream
      retained = Array(RecordBatch).new(batches.size)
      begin
        batches.each { |b| retained << b.retain }
        pin = StreamExportPin.new(schema, pool, strings, batches: retained)
        pin_id = register_stream_pin(pin)
        make_c_stream(pin_id)
      rescue ex
        retained.each(&.release)
        raise ex
      end
    end

    # Exports a lazy `RecordBatch` producer as an `ArrowArrayStream`.
    # The producer should return an owned `RecordBatch` per call and `nil` at end-of-stream.
    # `strings` is for consumers that do not know views, see `StringLayout`.
    #
    # When the consumer reads from a thread that Crystal did not create, the producer runs
    # in an isolated execution context of its own. It must not wait for fibers of a context
    # whose threads are all blocked in the C function that reads the stream.
    def export_stream(
      schema : Schema,
      producer : Proc(RecordBatch?),
      pool : MemoryPool = MemoryPool.default,
      *,
      strings : StringLayout = StringLayout::Views,
    ) : ArrowCABI::ArrowArrayStream
      pin = StreamExportPin.new(schema, pool, strings, producer: producer)
      pin_id = register_stream_pin(pin)
      make_c_stream(pin_id)
    end

    # Reads the `Schema` from an `ArrowArrayStream`.
    def import_stream_schema(c_stream : Pointer(ArrowCABI::ArrowArrayStream)) : Schema
      schema, wire_cols = read_stream_schema_with_wire(c_stream)
      key = {c_stream.address, c_stream.value.private_data.address}
      @@pin_mutex.synchronize do
        if wire_cols.any?(&.needs_wire_tracking?)
          @@stream_wire_schemas[key] = wire_cols
        else
          # An earlier stream at this address may not have gone through `release_stream`.
          @@stream_wire_schemas.delete(key)
        end
      end
      normalize_schema(schema)
    end

    # Pulls the next `RecordBatch` from an `ArrowArrayStream`, returning `nil` at end-of-stream.
    def import_stream_next(
      c_stream : Pointer(ArrowCABI::ArrowArrayStream),
      schema : Schema,
      pool : MemoryPool = MemoryPool.default,
    ) : RecordBatch?
      validate_stream_pointer(c_stream, require_next: true)
      c_array = ArrowCABI::ArrowArray.new
      rc = c_stream.value.get_next.call(c_stream, pointerof(c_array))
      if rc != 0
        msg = stream_last_error(c_stream) || "ArrowArrayStream.get_next failed with errno #{rc}"
        raise Error.new(msg)
      end
      key = {c_stream.address, c_stream.value.private_data.address}
      if c_array.release.pointer.null?
        @@pin_mutex.synchronize { @@stream_wire_schemas.delete(key) }
        return nil
      end
      wire_cols = @@pin_mutex.synchronize { @@stream_wire_schemas[key]? }
      importing(pointerof(c_array), pool, move: true) do |array, source|
        import_batch_with_wire(schema, wire_cols, array, source)
      end
    end

    # Consumes an entire `ArrowArrayStream` into `{Schema, Array(RecordBatch)}`.
    # Does NOT release `c_stream`; call `release_stream` when done.
    def import_stream(
      c_stream : Pointer(ArrowCABI::ArrowArrayStream),
      pool : MemoryPool = MemoryPool.default,
    ) : {Schema, Array(RecordBatch)}
      validate_stream_pointer(c_stream, require_schema: true, require_next: true)
      schema, wire_cols = read_stream_schema_with_wire(c_stream)
      norm_schema = normalize_schema(schema)
      batches = [] of RecordBatch
      begin
        loop do
          c_array = ArrowCABI::ArrowArray.new
          rc = c_stream.value.get_next.call(c_stream, pointerof(c_array))
          if rc != 0
            msg = stream_last_error(c_stream) || "ArrowArrayStream.get_next failed with errno #{rc}"
            raise Error.new(msg)
          end
          break if c_array.release.pointer.null?
          batches << importing(pointerof(c_array), pool, move: true) do |array, source|
            import_batch_with_wire(schema, wire_cols, array, source)
          end
        end
        {norm_schema, batches}
      rescue ex
        batches.each(&.release)
        raise ex
      end
    end

    # Invokes the C `release` callback on `c_stream` and clears any tracked wire schema state.
    def release_stream(c_stream : Pointer(ArrowCABI::ArrowArrayStream)) : Nil
      return if c_stream.null?
      key = {c_stream.address, c_stream.value.private_data.address}
      @@pin_mutex.synchronize { @@stream_wire_schemas.delete(key) }
      cb = c_stream.value.release
      return if cb.pointer.null?
      cb.call(c_stream)
    end

    # ------------------------------------------------------------------
    # C ABI Callbacks (Unwind-Safe: Exceptions NEVER Cross C ABI)
    # ------------------------------------------------------------------
    protected def stream_get_schema_cb(
      stream : ArrowCABI::ArrowArrayStream*,
      out_schema : ArrowCABI::ArrowSchema*,
    ) : Int32
      return 22_i32 if stream.null? || out_schema.null? || stream.value.private_data.null?
      # Running Crystal code crashes on a thread the GC does not know.
      return ForeignCalls.perform(:get_schema, stream, out_schema.as(Void*)) unless Thread.current?

      pin : StreamExportPin? = nil
      begin
        pin = lookup_stream_pin(stream.value.private_data.address)
        return 22_i32 unless pin

        pin.clear_error
        out_schema.value = export_schema(pin.schema, strings: pin.strings)
        0_i32
      rescue ex
        if p = pin
          begin
            p.set_error(try_dup_cstr(ex.message || ex.class.name))
          rescue
          end
        end
        5_i32
      end
    end

    protected def stream_get_next_cb(
      stream : ArrowCABI::ArrowArrayStream*,
      out_array : ArrowCABI::ArrowArray*,
    ) : Int32
      return 22_i32 if stream.null? || out_array.null? || stream.value.private_data.null?
      return ForeignCalls.perform(:get_next, stream, out_array.as(Void*)) unless Thread.current?

      pin : StreamExportPin? = nil
      begin
        pin = lookup_stream_pin(stream.value.private_data.address)
        return 22_i32 unless pin

        pin.clear_error
        batch = pin.pop_next_batch
        if batch.nil?
          out_array.value = ArrowCABI::ArrowArray.new
          return 0_i32
        end
        begin
          dense = batch.filtered? ? Kernels.compact(batch, pin.pool) : batch.retain
          begin
            out_array.value = export_batch_array(dense, pin.pool, pin.strings)
          ensure
            dense.release
          end
        ensure
          batch.release
        end
        0_i32
      rescue ex
        if p = pin
          begin
            p.set_error(try_dup_cstr(ex.message || ex.class.name))
          rescue
          end
        end
        5_i32
      end
    end

    protected def stream_get_last_error_cb(stream : ArrowCABI::ArrowArrayStream*) : LibC::Char*
      return Pointer(LibC::Char).null if stream.null? || stream.value.private_data.null?
      return ForeignCalls.last_error(stream) unless Thread.current?
      begin
        pin = lookup_stream_pin(stream.value.private_data.address)
        return Pointer(LibC::Char).null unless pin
        pin.last_error_cstr.as(LibC::Char*)
      rescue
        Pointer(LibC::Char).null
      end
    end

    protected def stream_release_cb(stream : ArrowCABI::ArrowArrayStream*) : Void
      return if stream.null?
      begin
        unless stream.value.private_data.null?
          pin_id = stream.value.private_data.address
          release_stream_pin(pin_id) unless defer_release?(PinKind::Stream, pin_id)
        end
      rescue
        # Never unwind across the C ABI boundary
      ensure
        stream.value.private_data = Pointer(Void).null
        stream.value.release = Proc(ArrowCABI::ArrowArrayStream*, Void).new(Pointer(Void).null, Pointer(Void).null)
      end
    end

    # Releases a leaf child living in its parent's arena. Runs on any thread: it uses
    # neither the GC nor the Crystal runtime.
    protected def release_schema_leaf_cb(ptr : ArrowCABI::ArrowSchema*) : Void
      return if ptr.null? || ptr.value.release.pointer.null?
      arena = ptr.value.private_data.as(Pointer(UInt8))
      ptr.value.private_data = Pointer(Void).null
      ptr.value.release = Proc(ArrowCABI::ArrowSchema*, Void).new(Pointer(Void).null, Pointer(Void).null)
      unref_schema_arena(arena)
    end

    protected def unref_schema_arena(arena : Pointer(UInt8)) : Nil
      AlignedLibC.free(arena.as(Void*)) if arena.as(Pointer(Atomic(Int32))).value.sub(1) == 1
    end

    # Consumers such as DuckDB and Arrow C++ release from their own worker threads. Taking
    # a lock or allocating there crashes, since Crystal and its GC do not know the thread.
    # Returns `true` after queueing the release instead: for a service thread once a stream
    # was exported, and for the next Crystal-side call otherwise.
    private def defer_release?(kind : PinKind, pin_id : UInt64) : Bool
      return false if Thread.current?
      raw = LibC.malloc(sizeof(DeferredRelease).to_u64)
      return true if raw.null? # Leaking the pin is the only safe choice left.
      push_deferred(raw.as(Pointer(DeferredRelease)), kind, pin_id)
      ForeignCalls.wake_for_releases
      true
    end

    protected def push_deferred(node : Pointer(DeferredRelease), kind : PinKind, pin_id : UInt64) : Nil
      head = @@deferred_releases.get
      loop do
        node.value = DeferredRelease.new(kind, pin_id, head)
        head, stored = @@deferred_releases.compare_and_set(head, node.address)
        return if stored
      end
    end

    protected def deferred_releases? : Bool
      @@deferred_releases.get != 0
    end

    # Performs the releases queued by `push_deferred`.
    protected def drain_deferred_releases : Nil
      settle_deferred_releases if @@deferred_releases.get(:relaxed) != 0
    end

    # Performs them and also waits for those another thread is performing.
    private def settle_deferred_releases : Nil
      @@drain_lock.synchronize do
        address = @@deferred_releases.swap(0_u64)
        while address != 0
          node = Pointer(DeferredRelease).new(address)
          entry = node.value
          address = entry.next_address
          if entry.kind.import?
            ForeignOwner.destroy(node.as(Pointer(ForeignOwner)))
            next
          end
          LibC.free(node.as(Void*))
          case entry.kind
          when .array?  then release_array_pin(entry.pin_id)
          when .schema? then release_schema_pin(entry.pin_id)
          else               release_stream_pin(entry.pin_id)
          end
        end
      end
    end

    private def release_stream_pin(pin_id : UInt64) : Nil
      pin = @@pin_mutex.synchronize { @@stream_pins.delete(pin_id) }
      pin.try(&.release_all)
    end

    private def release_schema_pin(pin_id : UInt64) : Nil
      pin = @@pin_mutex.synchronize { @@schema_pins.delete(pin_id) }
      return unless pin
      if pin.has_releasable_children?
        pin.child_count.times { |i| release_schema(pin.child_structs + i) }
      end
      release_schema(pin.dictionary_struct) unless pin.dictionary_struct.null?
      pin.release_all
    end

    private def release_array_pin(pin_id : UInt64) : Nil
      pin = @@pin_mutex.synchronize { @@array_pins.delete(pin_id) }
      return unless pin
      pin.child_count.times { |i| release_array(pin.child_structs + i) }
      release_array(pin.dictionary_struct) unless pin.dictionary_struct.null?
      pin.release_all
    end

    protected def release_schema_cb(ptr : ArrowCABI::ArrowSchema*) : Void
      return if ptr.null?
      begin
        unless ptr.value.private_data.null?
          pin_id = ptr.value.private_data.address
          release_schema_pin(pin_id) unless defer_release?(PinKind::Schema, pin_id)
        end
      rescue
        # Never unwind across the C ABI boundary
      ensure
        ptr.value.private_data = Pointer(Void).null
        ptr.value.release = Proc(ArrowCABI::ArrowSchema*, Void).new(Pointer(Void).null, Pointer(Void).null)
      end
    end

    protected def release_array_cb(ptr : ArrowCABI::ArrowArray*) : Void
      return if ptr.null?
      begin
        unless ptr.value.private_data.null?
          pin_id = ptr.value.private_data.address
          release_array_pin(pin_id) unless defer_release?(PinKind::Array, pin_id)
        end
      rescue
        # Never unwind across the C ABI boundary
      ensure
        ptr.value.private_data = Pointer(Void).null
        ptr.value.release = Proc(ArrowCABI::ArrowArray*, Void).new(Pointer(Void).null, Pointer(Void).null)
      end
    end

    # ------------------------------------------------------------------
    # Internal Schema / Wire Helpers
    # ------------------------------------------------------------------
    private def import_field_fast(c_schema : Pointer(ArrowCABI::ArrowSchema), col_idx : Int32) : Field
      cs = c_schema.value
      raise SchemaError.new("ArrowSchema has null format pointer") if cs.format.null?
      if cs.n_children < 0 || cs.n_children > Int32::MAX
        raise SchemaError.new("Invalid ArrowSchema n_children: #{cs.n_children}")
      end

      fp = cs.format.as(Pointer(UInt8))
      if cs.dictionary.null? && fp[0] != '+'.ord.to_u8
        dt, _ = parse_format_cstr(cs.format)
        name = cs.name.null? ? "col_#{col_idx}" : String.new(cs.name)
        nullable = (cs.flags & ArrowCABI::ARROW_FLAG_NULLABLE) != 0
        metadata = cs.metadata.null? ? nil : decode_metadata(cs.metadata)
        return Field.new(name, dt, nullable: nullable, metadata: metadata)
      end

      field, _ = import_field_with_wire(c_schema, "col_#{col_idx}")
      field
    end

    private def import_field_with_wire(
      c_schema : Pointer(ArrowCABI::ArrowSchema),
      fallback_name : String = "",
    ) : {Field, WireFieldInfo}
      raise SchemaError.new("Null ArrowSchema pointer") if c_schema.null?
      cs = c_schema.value
      raise SchemaError.new("ArrowSchema has null format pointer") if cs.format.null?
      if cs.n_children < 0 || cs.n_children > Int32::MAX
        raise SchemaError.new("Invalid ArrowSchema n_children: #{cs.n_children}")
      end

      fp = cs.format.as(Pointer(UInt8))
      name = cs.name.null? ? fallback_name : String.new(cs.name)
      nullable = (cs.flags & ArrowCABI::ARROW_FLAG_NULLABLE) != 0
      metadata = cs.metadata.null? ? nil : decode_metadata(cs.metadata)

      dt : DataType
      wire : WireFieldInfo

      if !cs.dictionary.null?
        idx_dt, _ = parse_format_cstr(cs.format)
        val_field, val_wire = import_field_with_wire(cs.dictionary, "")
        dict_ordered = (cs.flags & ArrowCABI::ARROW_FLAG_DICTIONARY_ORDERED) != 0
        base_dt = DataType.dictionary(idx_dt, val_field.data_type)
        dt = dict_ordered ? DataType.new(TypeKind::Dictionary, child_types: base_dt.child_types, keys_sorted: true) : base_dt
        wire = WireFieldInfo.new(dt, dictionary: val_wire)
      elsif fp[0] == '+'.ord.to_u8
        dt, wire = import_nested_type(cs, String.new(cs.format))
      else
        dt, sk = parse_format_cstr(cs.format)
        wire = WireFieldInfo.new(dt, layout: sk)
      end

      {Field.new(name, dt, nullable: nullable, metadata: metadata), wire}
    end

    private def import_schema_with_wire(
      c_schema : Pointer(ArrowCABI::ArrowSchema),
    ) : {Schema, Array(WireFieldInfo)}
      raise SchemaError.new("Null ArrowSchema pointer") if c_schema.null?
      cs = c_schema.value
      raise SchemaError.new("ArrowSchema has null format pointer") if cs.format.null?
      fp = cs.format.as(Pointer(UInt8))
      unless fp[0] == '+'.ord.to_u8 && fp[1] == 's'.ord.to_u8 && fp[2] == 0_u8
        raise SchemaError.new("Expected Arrow struct schema ('+s'), got #{String.new(cs.format).inspect}")
      end
      if cs.n_children < 0 || cs.n_children > Int32::MAX
        raise SchemaError.new("Invalid ArrowSchema n_children: #{cs.n_children}")
      end

      n = cs.n_children.to_i32
      raise SchemaError.new("ArrowSchema has null children pointer for #{n} children") if n > 0 && cs.children.null?
      fields = Array(Field).new(n)
      wires = Array(WireFieldInfo).new(n)
      n.times do |i|
        raise SchemaError.new("ArrowSchema child #{i} is null") if cs.children[i].null?
        f, w = import_field_with_wire(cs.children[i], "col_#{i}")
        fields << f
        wires << w
      end
      metadata = cs.metadata.null? ? nil : decode_metadata(cs.metadata)
      {Schema.new(owned_fields: fields, metadata: metadata), wires}
    end

    private def read_stream_schema_with_wire(
      c_stream : Pointer(ArrowCABI::ArrowArrayStream),
    ) : {Schema, Array(WireFieldInfo)}
      validate_stream_pointer(c_stream, require_schema: true)
      c_schema = ArrowCABI::ArrowSchema.new
      rc = c_stream.value.get_schema.call(c_stream, pointerof(c_schema))
      if rc != 0
        msg = stream_last_error(c_stream) || "ArrowArrayStream.get_schema failed with errno #{rc}"
        raise Error.new(msg)
      end
      begin
        import_schema_with_wire(pointerof(c_schema))
      ensure
        release_schema(pointerof(c_schema))
      end
    end

    private def validate_stream_pointer(
      c_stream : Pointer(ArrowCABI::ArrowArrayStream),
      require_schema : Bool = false,
      require_next : Bool = false,
    ) : Nil
      raise SchemaError.new("Null ArrowArrayStream pointer") if c_stream.null?
      if c_stream.value.release.pointer.null?
        raise SchemaError.new("ArrowArrayStream is already released (release callback is null)")
      end
      if require_schema && c_stream.value.get_schema.pointer.null?
        raise SchemaError.new("ArrowArrayStream has null get_schema callback")
      end
      if require_next && c_stream.value.get_next.pointer.null?
        raise SchemaError.new("ArrowArrayStream has null get_next callback")
      end
    end

    # Normalizes dictionary index types to Int32 recursively to match physical `DictionaryArray` storage.
    private def normalize_data_type(dt : DataType) : DataType
      types = dt.child_types
      return dt unless types
      types = types.map { |type| normalize_data_type(type) }
      types[0] = DataType.int32 if dt.dictionary?
      with_child_types(dt, types)
    end

    private def normalize_schema(schema : Schema) : Schema
      changed = false
      fields = Array(Field).new(schema.size) do |i|
        f = schema[i]
        ndt = normalize_data_type(f.data_type)
        if ndt != f.data_type
          changed = true
          Field.new(f.name, ndt, nullable: f.nullable?, metadata: f.metadata)
        else
          f
        end
      end
      changed ? Schema.new(fields, schema.metadata) : schema
    end

    private def infer_array_pool(array : ColumnArray) : MemoryPool?
      case array
      when PrimitiveArray  then array.values.pool
      when BooleanArray    then array.values.buffer.pool
      when Utf8ViewArray   then array.views.pool
      when BinaryViewArray then array.views.pool
      when Decimal128Array then array.values.pool
      when IntervalArray   then array.values.pool
      when ListArray       then array.offsets.pool
      when ListViewArray   then array.offsets.pool
      when MapArray        then array.offsets.pool
      when UnionArray      then array.type_ids.pool
      when FixedSizeBinaryArray
        array.values.pool
      when FixedSizeListArray, RunEndEncodedArray
        infer_array_pool(array.values)
      when DictionaryArray then array.keys.values.pool
      when StructArray
        array.children.first?.try { |c| infer_array_pool(c) } || array.validity.try(&.buffer.pool)
      when ConstantArray
        infer_array_pool(array.value)
      else
        nil
      end
    end

    # ------------------------------------------------------------------
    # Internal Batch & Array Import
    # ------------------------------------------------------------------
    private def import_batch_with_wire(
      schema : Schema,
      wire_cols : Array(WireFieldInfo)?,
      c_array : Pointer(ArrowCABI::ArrowArray),
      source : ImportSource,
    ) : RecordBatch
      raise SchemaError.new("Null ArrowArray pointer") if c_array.null?
      raw_len = c_array.value.length
      raw_off = c_array.value.offset
      raw_nc = c_array.value.n_children
      raise SchemaError.new("Invalid ArrowArray length: #{raw_len}") if raw_len < 0 || raw_len > Int32::MAX
      raise SchemaError.new("Invalid ArrowArray offset: #{raw_off}") if raw_off < 0 || raw_off > Int32::MAX
      raise SchemaError.new("Invalid ArrowArray n_children: #{raw_nc}") if raw_nc < 0 || raw_nc > Int32::MAX

      len = raw_len.to_i32
      offset = raw_off.to_i32
      n_cols = raw_nc.to_i32
      raise SchemaError.new("C ArrowArray children (#{n_cols}) != schema width (#{schema.size})") unless n_cols == schema.size
      raise SchemaError.new("C ArrowArray has null children pointer for #{n_cols} columns") if n_cols > 0 && c_array.value.children.null?

      reject_row_nulls(c_array, offset, len)

      cols = Array(ColumnArray).new(n_cols)
      begin
        n_cols.times do |i|
          wire = wire_cols.try(&.[i]?)
          col_dt = wire ? wire.data_type : schema[i].data_type
          cols << checked(import_child(c_array, i, col_dt, wire_cols, source, offset.to_i64, len.to_i64))
        end

        schema_mismatch = false
        n_cols.times do |i|
          if cols[i].data_type != schema[i].data_type
            schema_mismatch = true
            break
          end
        end

        out_schema = if schema_mismatch
                       norm_fields = Array(Field).new(n_cols) do |i|
                         f = schema[i]
                         if cols[i].data_type != f.data_type
                           Field.new(f.name, cols[i].data_type, nullable: f.nullable?, metadata: f.metadata)
                         else
                           f
                         end
                       end
                       Schema.new(norm_fields, schema.metadata)
                     else
                       schema
                     end

        RecordBatch.new(out_schema, cols, len)
      rescue ex
        cols.each(&.release)
        raise ex
      end
    end

    # A `RecordBatch` cannot represent a null row, only null values.
    private def reject_row_nulls(c_array : Pointer(ArrowCABI::ArrowArray), offset : Int32, len : Int32) : Nil
      return if c_array.value.null_count == 0 || c_array.value.n_buffers < 1 || c_array.value.buffers.null?
      bits = c_array.value.buffers[0].as(Pointer(UInt8))
      return if bits.null?
      len.times do |i|
        bit = offset.to_i64 + i
        if bits[bit >> 3].bit(bit & 7) == 0
          raise SchemaError.new("C ArrowArray row #{i} is null; a struct array with nulls cannot become a RecordBatch")
        end
      end
    end

    private def import_array_with_wire(
      c_array : Pointer(ArrowCABI::ArrowArray),
      dt : DataType,
      wire : WireFieldInfo?,
      source : ImportSource,
    ) : ColumnArray
      raise SchemaError.new("Null ArrowArray pointer") if c_array.null?
      pool = source.pool

      # Zero-copy fast path for unmodified Crystal-exported ArrowArrays on the same MemoryPool.
      # Retains the underlying refcounted ColumnArray directly so releasing the C struct still
      # clears live_export_pins while keeping the imported handle valid with zero buffer copies.
      if c_array.value.release.pointer == @@array_release_cb.pointer && !c_array.value.private_data.null?
        pin_id = c_array.value.private_data.address
        pin = @@pin_mutex.synchronize { @@array_pins[pin_id]? }
        if pin && (orig = pin.owned_array)
          if orig.length.to_i64 == c_array.value.length &&
             pin.exported_offset == c_array.value.offset &&
             pin.buffer_ptrs == c_array.value.buffers &&
             orig.data_type == dt && normalized?(dt)
            orig_pool = infer_array_pool(orig)
            if orig_pool.nil? || orig_pool.same?(pool)
              return orig.retain
            end
          end
        end
      end

      raw_len = c_array.value.length
      raw_off = c_array.value.offset
      raw_nb = c_array.value.n_buffers
      raw_nc = c_array.value.n_children
      raw_nulls = c_array.value.null_count

      raise SchemaError.new("Invalid ArrowArray length: #{raw_len}") if raw_len < 0 || raw_len > Int32::MAX
      raise SchemaError.new("Invalid ArrowArray offset: #{raw_off}") if raw_off < 0 || raw_off > Int32::MAX
      raise SchemaError.new("Invalid ArrowArray n_buffers: #{raw_nb}") if raw_nb < 0 || raw_nb > Int32::MAX
      raise SchemaError.new("Invalid ArrowArray n_children: #{raw_nc}") if raw_nc < 0 || raw_nc > Int32::MAX
      if raw_nulls < -1_i64 || raw_nulls > raw_len
        raise SchemaError.new("Invalid ArrowArray null_count #{raw_nulls} for length #{raw_len}")
      end

      len = raw_len.to_i32
      offset = raw_off.to_i32
      n_buffers = raw_nb.to_i32
      n_children = raw_nc.to_i32
      null_count = raw_nulls.to_i32
      bufs = c_array.value.buffers

      return NullColumnArray.new(len) if dt.kind.null?
      types = dt.child_types
      if types && !dt.dictionary? && n_children != (dt.map? ? 1 : types.size)
        raise SchemaError.new("Arrow #{dt.kind} array must have #{dt.map? ? 1 : types.size} children, got #{n_children}")
      end
      return import_run_end_encoded(c_array, dt, wire, offset, len, source) if dt.kind.run_end_encoded?

      raise SchemaError.new("ArrowArray has null buffers pointer for n_buffers=#{n_buffers}") if n_buffers > 0 && bufs.null?
      return import_union(c_array, dt, wire, offset, len, source) if dt.kind.union?

      validity = if n_buffers > 0
                   import_validity(bufs[0].as(Pointer(UInt8)), offset, len, null_count, pool)
                 elsif null_count > 0
                   raise SchemaError.new("ArrowArray declares null_count=#{null_count} with 0 buffers")
                 else
                   nil
                 end

      begin
        case dt.kind
        when .int8?  then import_primitive_checked(Int8, dt, bufs, n_buffers, offset, len, validity, source)
        when .int16? then import_primitive_checked(Int16, dt, bufs, n_buffers, offset, len, validity, source)
        when .int32?, .date32?, .time32?, .decimal32?
          import_primitive_checked(Int32, dt, bufs, n_buffers, offset, len, validity, source)
        when .int64?, .timestamp?, .duration?, .date64?, .time64?, .decimal64?
          import_primitive_checked(Int64, dt, bufs, n_buffers, offset, len, validity, source)
        when .uint8?   then import_primitive_checked(UInt8, dt, bufs, n_buffers, offset, len, validity, source)
        when .uint16?  then import_primitive_checked(UInt16, dt, bufs, n_buffers, offset, len, validity, source)
        when .uint32?  then import_primitive_checked(UInt32, dt, bufs, n_buffers, offset, len, validity, source)
        when .uint64?  then import_primitive_checked(UInt64, dt, bufs, n_buffers, offset, len, validity, source)
        when .float16? then import_primitive_checked(Float16, dt, bufs, n_buffers, offset, len, validity, source)
        when .float32? then import_primitive_checked(Float32, dt, bufs, n_buffers, offset, len, validity, source)
        when .float64? then import_primitive_checked(Float64, dt, bufs, n_buffers, offset, len, validity, source)
        when .decimal256?
          import_primitive_checked(Int256, dt, bufs, n_buffers, offset, len, validity, source)
        when .fixed_size_binary?
          import_fixed_size_binary(dt, bufs, n_buffers, offset, len, validity, source)
        when .fixed_size_list?
          raise SchemaError.new("Arrow FixedSizeList requires at least 1 buffer, got 0") if n_buffers == 0
          import_fixed_size_list(c_array, dt, wire, offset, len, validity, source)
        when .list_view?
          import_list_view(c_array, dt, wire, offset, len, validity, source)
        when .boolean?
          raise SchemaError.new("Arrow Boolean requires at least 2 buffers, got #{n_buffers}") unless n_buffers >= 2
          if len == 0
            BooleanArray.new(ValidityBitmap.new(AlignedBuffer.allocate(0_i64, pool: pool), 0, 0), nil, 0)
          else
            raise SchemaError.new("Arrow Boolean missing values buffer") if bufs[1].null?
            words = ValidityBitmap.words_for_bits(len)
            val_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: false)
            begin
              copy_bitmap_bits(bufs[1].as(Pointer(UInt8)), offset, len, val_buf)
              BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), validity, len)
            rescue ex
              val_buf.release
              raise ex
            end
          end
        when .utf8_view?
          sk = wire ? wire.layout : WireLayout::Default
          case sk
          when .utf8?
            import_offset_varbinary(Utf8ViewArray, Int32, bufs, n_buffers, offset, len, validity, source)
          when .large_utf8?
            import_offset_varbinary(Utf8ViewArray, Int64, bufs, n_buffers, offset, len, validity, source)
          else
            import_view_array(Utf8ViewArray, Utf8ViewArrayBuilder, bufs, n_buffers, offset, len, validity, source)
          end
        when .binary_view?
          sk = wire ? wire.layout : WireLayout::Default
          case sk
          when .binary?
            import_offset_varbinary(BinaryViewArray, Int32, bufs, n_buffers, offset, len, validity, source)
          when .large_binary?
            import_offset_varbinary(BinaryViewArray, Int64, bufs, n_buffers, offset, len, validity, source)
          else
            import_view_array(BinaryViewArray, BinaryViewArrayBuilder, bufs, n_buffers, offset, len, validity, source)
          end
        when .decimal128?
          raise SchemaError.new("Arrow Decimal128 requires at least 2 buffers, got #{n_buffers}") unless n_buffers >= 2
          raise SchemaError.new("Arrow Decimal128 missing values buffer") if len > 0 && bufs[1].null?
          byte_len = len.to_i64 * Decimal128Array::BYTE_WIDTH
          buf = source.buffer(bufs[1].as(Pointer(UInt8)) + offset.to_i64 * Decimal128Array::BYTE_WIDTH, byte_len, alignof(Int128))
          begin
            Decimal128Array.new(buf, len, validity, dt)
          rescue ex
            buf.release
            raise ex
          end
        when .interval?
          raise SchemaError.new("Arrow Interval requires at least 2 buffers, got #{n_buffers}") unless n_buffers >= 2
          raise SchemaError.new("Arrow Interval missing values buffer") if len > 0 && bufs[1].null?
          bw = dt.primitive_byte_width.not_nil!.to_i64
          byte_len = len.to_i64 * bw
          buf = source.buffer(bufs[1].as(Pointer(UInt8)) + offset.to_i64 * bw, byte_len, Math.min(bw, 8_i64).to_i32)
          begin
            IntervalArray.new(buf, len, validity, dt)
          rescue ex
            buf.release
            raise ex
          end
        when .list?
          raise SchemaError.new("Arrow List requires at least 2 buffers, got #{n_buffers}") unless n_buffers >= 2
          raise SchemaError.new("Arrow List missing offsets buffer") if len > 0 && bufs[1].null?
          offsets_buf = import_offsets(bufs[1], offset, len, wire.try(&.layout.large_list?) || false, source)
          list_values : ColumnArray? = nil
          begin
            list_values = import_child(c_array, 0, dt.list_element_type, wire.try(&.children), source)
            validate_offsets(offsets_buf.as_ptr(Int32), len, list_values.length)
            ListArray.new(offsets_buf, list_values, len, validity, 0, with_child_types(dt, [list_values.data_type]))
          rescue ex
            list_values.try(&.release)
            offsets_buf.release
            raise ex
          end
        when .map?
          raise SchemaError.new("Arrow Map requires at least 2 buffers, got #{n_buffers}") unless n_buffers >= 2
          raise SchemaError.new("Arrow Map missing offsets buffer") if len > 0 && bufs[1].null?
          offsets_buf = import_offsets(bufs[1], offset, len, false, source)
          entries_raw : ColumnArray? = nil
          begin
            entries_dt = DataType.struct_type(dt.child_fields || [] of Field)
            entries_raw = import_child(c_array, 0, entries_dt, wire.try(&.children), source)
            entries = entries_raw.as(StructArray)
            validate_offsets(offsets_buf.as_ptr(Int32), len, entries.length)
            out_dt = with_child_types(dt, entries.children.map(&.data_type))
            MapArray.new(offsets_buf, entries, len, validity, 0, out_dt)
          rescue ex
            entries_raw.try(&.release)
            offsets_buf.release
            raise ex
          end
        when .struct?
          raise SchemaError.new("Arrow Struct requires at least 1 buffer, got #{n_buffers}") unless n_buffers >= 1
          Handles.collect do |handles|
            children = (types || [] of DataType).map_with_index do |type, i|
              handles.add(import_child(c_array, i, type, wire.try(&.children), source, offset.to_i64, len.to_i64)).as(ColumnArray)
            end
            StructArray.new(dt.child_names || [] of String, children, len, validity, with_child_types(dt, children.map(&.data_type)))
          end
        when .dictionary?
          raise SchemaError.new("Arrow Dictionary requires at least 2 buffers, got #{n_buffers}") unless n_buffers >= 2
          raise SchemaError.new("Arrow Dictionary array missing dictionary pointer") if c_array.value.dictionary.null?
          raise SchemaError.new("Arrow Dictionary missing keys buffer") if len > 0 && bufs[1].null?
          dict_wire = wire.try(&.dictionary)
          dict_values = import_array_with_wire(c_array.value.dictionary, dt.dict_value_type, dict_wire, source)
          keys : Int32Array? = nil
          begin
            keys = import_dictionary_keys(dt.dict_index_type, bufs[1], offset, len, dict_values.length, validity, source)
            norm_dt = with_child_types(dt, [DataType.int32, dict_values.data_type])
            DictionaryArray.new(keys, dict_values, validity, norm_dt)
          rescue ex
            keys.try(&.release)
            dict_values.release
            raise ex
          end
        else
          raise UnsupportedError.new("Arrow C Data Interface import unsupported for #{dt}")
        end
      rescue ex
        validity.try(&.release)
        raise ex
      end
    end

    # Returns the `len + 1` list or map offsets starting at `offset`, narrowing 64-bit ones.
    private def import_offsets(src : Void*, offset : Int32, len : Int32, large : Bool, source : ImportSource) : AlignedBuffer
      bytes = (len.to_i64 + 1) * sizeof(Int32)
      # An empty array may have no offsets at all, or a pointer to a buffer without any.
      return AlignedBuffer.allocate(bytes, pool: source.pool, zero: true) if len == 0
      return source.buffer((src.as(Pointer(Int32)) + offset).as(Pointer(UInt8)), bytes, sizeof(Int32)) unless large

      buf = AlignedBuffer.allocate(bytes, pool: source.pool, zero: false)
      wide = src.as(Pointer(Int64)) + offset
      dst = buf.as_ptr(Int32)
      (len.to_i64 + 1).times do |i|
        # Out-of-range values become -1, which `validate_offsets` rejects.
        dst[i] = 0 <= wide[i] <= Int32::MAX ? wide[i].to_i32! : -1
      end
      buf
    end

    # Raises unless offsets start at or above 0, never decrease, and end within the child.
    private def validate_offsets(offsets : Pointer(Int32), len : Int32, child_length : Int32) : Nil
      decreasing = false
      i = 0
      while i < len
        decreasing |= offsets[i] > offsets[i + 1]
        i += 1
      end
      if decreasing || offsets[0] < 0 || offsets[len] > child_length
        raise SchemaError.new("Invalid Arrow List offsets (first #{offsets[0]}, last #{offsets[len]}, child length #{child_length})")
      end
    end

    # Raises for a non-null row whose key is not below `dictionary_size`. Keys under null
    # rows may hold anything, so become 0 unless they are in range.
    private def import_dictionary_keys(
      idx_dt : DataType,
      raw_ptr : Void*,
      offset : Int32,
      len : Int32,
      dictionary_size : Int32,
      validity : ValidityBitmap?,
      source : ImportSource,
    ) : Int32Array
      # `UInt32` keys below the size of a dictionary look the same as `Int32`. Narrower and
      # wider ones have to be converted, since arrays keep their keys as `Int32`.
      if idx_dt.kind.int32? || idx_dt.kind.uint32?
        keys = raw_ptr.as(Pointer(Int32)) + offset
        if keys_in_range?(keys, len, dictionary_size)
          buf = source.buffer(keys.as(Pointer(UInt8)), len.to_i64 * sizeof(Int32), sizeof(Int32))
          return Int32Array.new(buf, len, nil, DataType.int32)
        end
      end

      buf = AlignedBuffer.allocate(len.to_i64 * sizeof(Int32), pool: source.pool, zero: false)
      begin
        dst = buf.as_ptr(Int32)
        {% begin %}
          case idx_dt.kind
          {% for type in %w(Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64) %}
          when .{{ type.downcase.id }}?
            narrow_keys(raw_ptr.as(Pointer({{ type.id }})) + offset, dst, len, dictionary_size, validity)
          {% end %}
          else
            raise SchemaError.new("Unsupported Arrow Dictionary index type #{idx_dt}")
          end
        {% end %}
        Int32Array.new(buf, len, nil, DataType.int32)
      rescue ex
        buf.release
        raise ex
      end
    end

    private def keys_in_range?(keys : Pointer(T), len : Int32, dictionary_size : Int32) : Bool forall T
      return true if len == 0
      {% begin %}
        # Negative keys turn into more than `T::MAX`.
        {% unsigned = T.name.starts_with?("U") ? T : "U#{T.name}".id %}
        bits = keys.as(Pointer({{ unsigned }}))
        highest = {{ unsigned }}.zero
        i = 0_i64
        while i < len
          highest = bits[i] > highest ? bits[i] : highest
          i &+= 1
        end
        highest <= T::MAX && highest < dictionary_size
      {% end %}
    end

    private def narrow_keys(
      keys : Pointer(T),
      dst : Pointer(Int32),
      len : Int32,
      dictionary_size : Int32,
      validity : ValidityBitmap?,
    ) : Nil forall T
      if keys_in_range?(keys, len, dictionary_size)
        i = 0_i64
        while i < len
          dst[i] = keys[i].to_i32!
          i &+= 1
        end
        return
      end

      len.times do |i|
        key = keys[i]
        if 0 <= key < dictionary_size
          dst[i] = key.to_i32!
        elsif validity && validity.null?(i)
          dst[i] = 0
        elsif !(Int32::MIN <= key <= Int32::MAX)
          raise CastError.new("Arrow Dictionary #{T} key #{key} at index #{i} does not fit Int32")
        else
          raise SchemaError.new("Arrow Dictionary key #{key} at index #{i} out of bounds for dictionary size #{dictionary_size}")
        end
      end
    end

    private def export_batch_array(batch : RecordBatch, pool : MemoryPool, strings : StringLayout) : ArrowCABI::ArrowArray
      n = batch.column_count
      child_structs = Pointer(ArrowCABI::ArrowArray).null
      child_ptrs = Pointer(ArrowCABI::ArrowArray*).null
      bufs = Pointer(Void*).null
      exported_children = 0

      begin
        child_structs = alloc_c_array(ArrowCABI::ArrowArray, n)
        child_ptrs = alloc_c_array(Pointer(ArrowCABI::ArrowArray), n)
        n.times do |i|
          child_structs[i] = export_array(batch[i], pool, strings: strings)
          child_ptrs[i] = child_structs + i
          exported_children = i + 1
        end

        bufs = alloc_c_array(Pointer(Void), 1)
        bufs[0] = Pointer(Void).null
        pin_id = register_array_pin(ArrayExportPin.new(nil, bufs, child_ptrs, child_structs, n))

        arr = ArrowCABI::ArrowArray.new
        arr.length = batch.row_count.to_i64
        arr.null_count = 0_i64
        arr.offset = 0_i64
        arr.n_buffers = 1_i64
        arr.buffers = bufs
        arr.n_children = n.to_i64
        arr.children = child_ptrs
        arr.dictionary = Pointer(ArrowCABI::ArrowArray).null
        arr.release = @@array_release_cb
        arr.private_data = Pointer(Void).new(pin_id)
        arr
      rescue ex
        exported_children.times { |i| release_array(child_structs + i) }
        AlignedLibC.free(bufs.as(Void*)) unless bufs.null?
        AlignedLibC.free(child_ptrs.as(Void*)) unless child_ptrs.null?
        AlignedLibC.free(child_structs.as(Void*)) unless child_structs.null?
        raise ex
      end
    end

    private def export_fixed_width_buffers(
      values : AlignedBuffer,
      validity : ValidityBitmap?,
      elem_bytes : Int64,
      arr : Pointer(ArrowCABI::ArrowArray),
    ) : {Pointer(Void*), Array(AlignedBuffer)?}
      bufs = alloc_c_array(Pointer(Void), 2)
      owned_buffers : Array(AlignedBuffer)? = nil
      begin
        if v = validity
          bit_off = v.bit_offset.to_i64
          val_byte_off = values.byte_offset
          if bit_off == 0_i64
            bufs[0] = v.buffer.data_ptr.as(Void*)
            bufs[1] = values.data_ptr.as(Void*)
            arr.value.offset = 0_i64
          elsif bit_off * elem_bytes <= val_byte_off
            base_byte_off = val_byte_off - bit_off * elem_bytes
            bufs[0] = v.buffer.data_ptr.as(Void*)
            bufs[1] = (values.allocation.pointer + base_byte_off).as(Void*)
            arr.value.offset = bit_off
          else
            repacked = repack_bitmap_to_zero_offset(v)
            owned_buffers = [repacked]
            bufs[0] = repacked.data_ptr.as(Void*)
            bufs[1] = values.data_ptr.as(Void*)
            arr.value.offset = 0_i64
          end
        else
          bufs[0] = Pointer(Void).null
          bufs[1] = values.data_ptr.as(Void*)
          arr.value.offset = 0_i64
        end
        arr.value.n_buffers = 2_i64
        arr.value.buffers = bufs
        {bufs, owned_buffers}
      rescue ex
        owned_buffers.try(&.each(&.release))
        AlignedLibC.free(bufs.as(Void*)) unless bufs.null?
        raise ex
      end
    ensure
      Arrow.keep_alive(validity, values, repacked)
    end

    # Returns the keys of `array` as the index type its `DataType` declares.
    # Null slots become 0. Raises `CastError` if a key does not fit.
    private def cast_dictionary_keys(array : DictionaryArray) : AlignedBuffer
      type = array.data_type.dict_index_type
      width = type.primitive_byte_width || raise TypeError.new("Invalid dictionary index type #{type}")
      buf = AlignedBuffer.allocate(array.length.to_i64 * width, pool: array.keys.values.pool, zero: true)
      begin
        case type.kind
        when .int8?   then cast_keys(array, buf.as_ptr(Int8))
        when .int16?  then cast_keys(array, buf.as_ptr(Int16))
        when .int64?  then cast_keys(array, buf.as_ptr(Int64))
        when .uint8?  then cast_keys(array, buf.as_ptr(UInt8))
        when .uint16? then cast_keys(array, buf.as_ptr(UInt16))
        when .uint32? then cast_keys(array, buf.as_ptr(UInt32))
        when .uint64? then cast_keys(array, buf.as_ptr(UInt64))
        else               raise TypeError.new("Invalid dictionary index type #{type}")
        end
        buf
      rescue ex
        buf.release
        raise ex
      end
    ensure
      Arrow.keep_alive(buf)
    end

    private def cast_keys(array : DictionaryArray, dst : Pointer(T)) : Nil forall T
      array.length.times do |i|
        next if array.null?(i)
        key = array.keys.raw_value(i)
        unless T::MIN <= key <= T::MAX
          raise CastError.new("Dictionary key #{key} at row #{i} does not fit index type #{T}")
        end
        dst[i] = T.new!(key)
      end
    end

    private def export_view_buffers(
      retained : Utf8ViewArray | BinaryViewArray,
      arr : Pointer(ArrowCABI::ArrowArray),
      owned_buffers : Array(AlignedBuffer),
    ) : Pointer(Void*)
      # Per Apache Arrow C Data Interface spec for StringView/BinaryView:
      # buffers[0]        = validity bitmap
      # buffers[1]        = views buffer (16 bytes per element)
      # buffers[2..2+k-1] = k variadic data buffers
      # buffers[2+k]      = variadic buffer sizes (int64_t[k], byte lengths of each data buffer)
      n_data = retained.data_buffers.size
      n_bufs = 3 + n_data
      bufs = alloc_c_array(Pointer(Void), n_bufs)
      begin
        elem_bytes = sizeof(StringView).to_i64
        if v = retained.validity
          bit_off = v.bit_offset.to_i64
          views_byte_off = retained.views.byte_offset
          if bit_off == 0_i64
            bufs[0] = v.buffer.data_ptr.as(Void*)
            bufs[1] = retained.views.data_ptr.as(Void*)
            arr.value.offset = 0_i64
          elsif bit_off * elem_bytes <= views_byte_off
            base_byte_off = views_byte_off - bit_off * elem_bytes
            bufs[0] = v.buffer.data_ptr.as(Void*)
            bufs[1] = (retained.views.allocation.pointer + base_byte_off).as(Void*)
            arr.value.offset = bit_off
          else
            repacked = repack_bitmap_to_zero_offset(v)
            owned_buffers << repacked
            bufs[0] = repacked.data_ptr.as(Void*)
            bufs[1] = retained.views.data_ptr.as(Void*)
            arr.value.offset = 0_i64
          end
        else
          bufs[0] = Pointer(Void).null
          bufs[1] = retained.views.data_ptr.as(Void*)
          arr.value.offset = 0_i64
        end

        sizes_buf = AlignedBuffer.allocate(Math.max(1, n_data).to_i64 * sizeof(Int64), pool: retained.views.pool, zero: true)
        owned_buffers << sizes_buf
        sizes_ptr = sizes_buf.as_ptr(Int64)
        retained.data_buffers.each_with_index do |db, idx|
          bufs[2 + idx] = db.data_ptr.as(Void*)
          sizes_ptr[idx] = db.byte_length.to_i64
        end
        bufs[2 + n_data] = sizes_buf.data_ptr.as(Void*)

        arr.value.n_buffers = n_bufs.to_i64
        arr.value.buffers = bufs
        bufs
      rescue ex
        AlignedLibC.free(bufs.as(Void*)) unless bufs.null?
        raise ex
      end
    ensure
      Arrow.keep_alive(retained, repacked, sizes_buf)
    end

    private def export_offset_list_buffers(
      offsets : AlignedBuffer,
      list_offset : Int32,
      validity : ValidityBitmap?,
      arr : Pointer(ArrowCABI::ArrowArray),
    ) : {Pointer(Void*), Array(AlignedBuffer)?}
      bufs = alloc_c_array(Pointer(Void), 2)
      owned_buffers : Array(AlignedBuffer)? = nil
      begin
        if v = validity
          if v.bit_offset == list_offset
            bufs[0] = v.buffer.data_ptr.as(Void*)
            bufs[1] = offsets.data_ptr.as(Void*)
            arr.value.offset = list_offset.to_i64
          else
            repacked = repack_bitmap_to_zero_offset(v)
            owned_buffers = [repacked]
            bufs[0] = repacked.data_ptr.as(Void*)
            bufs[1] = (offsets.as_ptr(Int32) + list_offset).as(Void*)
            arr.value.offset = 0_i64
          end
        else
          bufs[0] = Pointer(Void).null
          bufs[1] = (offsets.as_ptr(Int32) + list_offset).as(Void*)
          arr.value.offset = 0_i64
        end
        arr.value.n_buffers = 2_i64
        arr.value.buffers = bufs
        {bufs, owned_buffers}
      rescue ex
        owned_buffers.try(&.each(&.release))
        AlignedLibC.free(bufs.as(Void*)) unless bufs.null?
        raise ex
      end
    ensure
      Arrow.keep_alive(validity, offsets, repacked)
    end

    # Imports standard Arrow Utf8 ("u"), LargeUtf8 ("U"), Binary ("z"), or LargeBinary ("Z")
    # arrays into `Utf8ViewArray` or `BinaryViewArray`.
    private def import_offset_varbinary(
      array_type : A.class,
      offset_type : O.class,
      bufs : Pointer(Void*),
      n_buffers : Int32,
      offset : Int32,
      len : Int32,
      validity : ValidityBitmap?,
      source : ImportSource,
    ) : ColumnArray forall A, O
      raise SchemaError.new("Arrow variable-width array requires at least 3 buffers, got #{n_buffers}") unless n_buffers >= 3
      return A.new(AlignedBuffer.allocate(0_i64, pool: source.pool), [] of AlignedBuffer, 0, nil) if len == 0
      raise SchemaError.new("Arrow variable-width array missing offsets buffer") if bufs[1].null?

      views = AlignedBuffer.allocate(len.to_i64 * sizeof(StringView), pool: source.pool, zero: false)
      data = [] of AlignedBuffer
      begin
        data = OffsetViews(O).new(
          bufs[1].as(Pointer(O)) + offset, bufs[2].as(Pointer(UInt8)), len, validity, views.as_ptr(StringView)
        ).build(source)
        A.new(views, data, len, validity)
      rescue ex
        data.each(&.release)
        views.release
        raise ex
      end
    end

    # Imports Arrow StringView ("vu") or BinaryView ("vz") with full bounds validation.
    # Uses bulk AlignedLibC.memcpy when variadic_buffer_sizes is available.
    private def import_view_array(
      array_type : A.class,
      builder_type : B.class,
      bufs : Pointer(Void*),
      n_buffers : Int32,
      offset : Int32,
      len : Int32,
      validity : ValidityBitmap?,
      source : ImportSource,
    ) : A forall A, B
      label = A == Utf8ViewArray ? "StringView" : "BinaryView"
      raise SchemaError.new("Arrow #{label} requires at least 3 buffers, got #{n_buffers}") unless n_buffers >= 3
      if len == 0
        return A.new(AlignedBuffer.allocate(0_i64, pool: source.pool), [] of AlignedBuffer, 0, nil)
      end
      raise SchemaError.new("Arrow #{label} missing views buffer") if bufs[1].null?

      n_data_bufs = n_buffers - 3
      sizes_raw = bufs[2 + n_data_bufs]
      views_ptr = bufs[1].as(Pointer(StringView)) + offset

      if n_data_bufs == 0 || !sizes_raw.null?
        sizes_ptr = n_data_bufs > 0 ? sizes_raw.as(Pointer(Int64)) : Pointer(Int64).null
        n_data_bufs.times do |b|
          sz = sizes_ptr[b]
          if sz < 0_i64
            raise SchemaError.new("Arrow #{label} variadic buffer #{b} has negative size #{sz}")
          end
          if sz > 0_i64 && bufs[2 + b].null?
            raise SchemaError.new("Arrow #{label} variadic buffer #{b} is null with size #{sz}")
          end
        end

        views_bytes = len.to_i64 * sizeof(StringView).to_i64
        views_buf = if validity
                      # Null rows need empty views.
                      AlignedBuffer.allocate(views_bytes, pool: source.pool, zero: false)
                    else
                      source.buffer(views_ptr.as(Pointer(UInt8)), views_bytes, alignof(StringView))
                    end
        data = Array(AlignedBuffer).new(n_data_bufs)
        begin
          views = views_buf.as_ptr(StringView)
          ViewCheck.copy_valid(views_ptr, views, len, validity) if validity
          check = ViewCheck.new((bufs + 2).as(Pointer(Pointer(UInt8))), sizes_ptr, n_data_bufs)
          if row = check.first_invalid(views, len)
            raise SchemaError.new("Arrow #{label} view at index #{row} #{check.problem(views + row)}")
          end
          n_data_bufs.times do |b|
            data << source.buffer(bufs[2 + b].as(Pointer(UInt8)), sizes_ptr[b], 1)
          end
          A.new(views_buf, data, len, validity)
        rescue ex
          data.each(&.release)
          views_buf.release
          raise ex
        end
      else
        builder = B.new(len, pool: source.pool)
        begin
          len.times do |i|
            if validity && validity.null?(i)
              builder.append_null
            else
              v = views_ptr[i]
              if v.length < 0
                raise SchemaError.new("Arrow #{label} view at index #{i} has negative length #{v.length}")
              end
              if v.inline?
                src = (views_ptr + i).as(Pointer(UInt8)) + 4
                builder.append_bytes(Bytes.new(src, v.length))
              else
                bidx = v.buffer_index
                if bidx < 0 || bidx >= n_data_bufs
                  raise SchemaError.new("Arrow #{label} buffer_index #{bidx} out of bounds for #{n_data_bufs} data buffers")
                end
                if bufs[2 + bidx].null?
                  raise SchemaError.new("Arrow #{label} data buffer #{bidx} is null")
                end
                if v.buffer_offset < 0
                  raise SchemaError.new("Arrow #{label} view at index #{i} has negative buffer_offset #{v.buffer_offset}")
                end
                data_ptr = bufs[2 + bidx].as(Pointer(UInt8)) + v.buffer_offset
                builder.append_bytes(Bytes.new(data_ptr, v.length))
              end
            end
          end
          result = builder.finish
          validity.try(&.release)
          result
        rescue ex
          builder.release
          raise ex
        end
      end
    end

    # Word-accelerated bitmap copy into a zero-offset `AlignedBuffer` (sized for `words_for_bits(len)` UInt64 words).
    # Uses `AlignedLibC.memcpy` when `bit_offset % 8 == 0`, and shifted `UInt64` word copies otherwise.
    private def copy_bitmap_bits(
      src_ptr : Pointer(UInt8),
      bit_offset : Int32,
      len : Int32,
      dst_buf : AlignedBuffer,
    ) : Nil
      return if len <= 0
      words = ValidityBitmap.words_for_bits(len)
      dst_words = dst_buf.as_ptr(UInt64)

      if (bit_offset & 7) == 0
        dst_words[words - 1] = 0_u64
        n_bytes = (len + 7) >> 3
        AlignedLibC.memcpy(dst_buf.data_ptr.as(Void*), (src_ptr + (bit_offset >> 3)).as(Void*), n_bytes.to_u64)
        rem = len & 63
        if rem != 0
          dst_words[words - 1] &= (1_u64 << rem) - 1_u64
        end
      else
        src_byte_len = (bit_offset.to_i64 + len.to_i64 + 7_i64) >> 3
        full_words = len >> 6
        bit_shift = bit_offset & 7
        inv_shift = 64 - bit_shift

        full_words.times do |w|
          byte_pos = (bit_offset.to_i64 + (w.to_i64 << 6)) >> 3
          lo = 0_u64
          Intrinsics.memcpy(pointerof(lo).as(Void*), (src_ptr + byte_pos).as(Void*), 8_u64, false)
          hi = src_ptr[byte_pos + 8_i64].to_u64
          dst_words[w] = (lo >> bit_shift) | (hi << inv_shift)
        end

        if full_words < words
          tail_word = ValidityBitmap.read_word_at(src_ptr, src_byte_len, bit_offset.to_i64 + (full_words.to_i64 << 6))
          rem = len & 63
          tail_word &= (1_u64 << rem) - 1_u64 if rem != 0
          dst_words[full_words] = tail_word
        end
      end
    ensure
      Arrow.keep_alive(dst_buf)
    end

    private def repack_bitmap_to_zero_offset(bm : ValidityBitmap) : AlignedBuffer
      len = bm.length
      words = ValidityBitmap.words_for_bits(len)
      out_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: bm.buffer.pool, zero: false)
      copy_bitmap_bits(bm.buffer.data_ptr, bm.bit_offset, len, out_buf)
      out_buf
    ensure
      Arrow.keep_alive(bm)
    end

    private def import_validity(
      src_ptr : Pointer(UInt8),
      offset : Int32,
      len : Int32,
      null_count : Int32,
      pool : MemoryPool,
    ) : ValidityBitmap?
      if src_ptr.null?
        if null_count > 0
          raise SchemaError.new("Arrow array declares null_count=#{null_count} but validity buffer is null")
        end
        return nil
      end
      return nil if len == 0 || null_count == 0

      words = ValidityBitmap.words_for_bits(len)
      buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: false)
      begin
        copy_bitmap_bits(src_ptr, offset, len, buf)
        ValidityBitmap.new(buf, 0, len)
      rescue ex
        buf.release
        raise ex
      end
    end

    private def import_primitive_checked(
      type : T.class,
      dt : DataType,
      bufs : Pointer(Void*),
      n_buffers : Int32,
      offset : Int32,
      len : Int32,
      validity : ValidityBitmap?,
      source : ImportSource,
    ) : PrimitiveArray(T) forall T
      raise SchemaError.new("Arrow #{dt} requires at least 2 buffers, got #{n_buffers}") unless n_buffers >= 2
      raise SchemaError.new("Arrow #{dt} missing values buffer") if len > 0 && bufs[1].null?
      buf = source.buffer((bufs[1].as(Pointer(T)) + offset).as(Pointer(UInt8)), len.to_i64 * sizeof(T), alignof(T))
      begin
        PrimitiveArray(T).new(buf, len, validity, dt)
      rescue ex
        buf.release
        raise ex
      end
    end

    private def make_c_stream(pin_id : UInt64) : ArrowCABI::ArrowArrayStream
      ForeignCalls.start
      s = ArrowCABI::ArrowArrayStream.new
      s.get_schema = ->(st : ArrowCABI::ArrowArrayStream*, out_s : ArrowCABI::ArrowSchema*) {
        CDataInterface.stream_get_schema_cb(st, out_s)
      }
      s.get_next = ->(st : ArrowCABI::ArrowArrayStream*, out_a : ArrowCABI::ArrowArray*) {
        CDataInterface.stream_get_next_cb(st, out_a)
      }
      s.get_last_error = ->(st : ArrowCABI::ArrowArrayStream*) {
        CDataInterface.stream_get_last_error_cb(st)
      }
      s.release = ->(st : ArrowCABI::ArrowArrayStream*) {
        CDataInterface.stream_release_cb(st)
      }
      s.private_data = Pointer(Void).new(pin_id)
      s
    end

    private def stream_last_error(c_stream : Pointer(ArrowCABI::ArrowArrayStream)) : String?
      cb = c_stream.value.get_last_error
      return nil if cb.pointer.null?
      err_ptr = cb.call(c_stream)
      err_ptr.null? ? nil : String.new(err_ptr)
    end

    private def register_array_pin(pin : ArrayExportPin) : UInt64
      id = @@next_pin_id.add(1_u64)
      drain_deferred_releases
      @@pin_mutex.synchronize { @@array_pins[id] = pin }
      id
    end

    private def register_schema_pin(pin : SchemaExportPin) : UInt64
      id = @@next_pin_id.add(1_u64)
      drain_deferred_releases
      @@pin_mutex.synchronize { @@schema_pins[id] = pin }
      id
    end

    private def register_stream_pin(pin : StreamExportPin) : UInt64
      id = @@next_pin_id.add(1_u64)
      drain_deferred_releases
      @@pin_mutex.synchronize { @@stream_pins[id] = pin }
      id
    end

    private def lookup_stream_pin(id : UInt64) : StreamExportPin?
      @@pin_mutex.synchronize { @@stream_pins[id]? }
    end

    private def dup_cstr(str : String) : Pointer(UInt8)
      sz = str.bytesize + 1
      raw = LibC.malloc(sz.to_u64)
      raise Error.new("malloc failed for C string") if raw.null?
      ptr = raw.as(Pointer(UInt8))
      AlignedLibC.memcpy(ptr.as(Void*), str.to_unsafe.as(Void*), str.bytesize.to_u64) if str.bytesize > 0
      ptr[str.bytesize] = 0_u8
      ptr
    end

    # Non-raising variant for use inside C ABI callbacks (returns null on failure).
    private def try_dup_cstr(str : String) : Pointer(UInt8)
      begin
        sz = str.bytesize + 1
        raw = LibC.malloc(sz.to_u64)
        return Pointer(UInt8).null if raw.null?
        ptr = raw.as(Pointer(UInt8))
        AlignedLibC.memcpy(ptr.as(Void*), str.to_unsafe.as(Void*), str.bytesize.to_u64) if str.bytesize > 0
        ptr[str.bytesize] = 0_u8
        ptr
      rescue
        Pointer(UInt8).null
      end
    end

    private def alloc_c_array(type : T.class, count : Int32) : Pointer(T) forall T
      return Pointer(T).null if count <= 0
      bytes = count.to_u64 * sizeof(T).to_u64
      raw = LibC.malloc(bytes)
      raise Error.new("malloc failed for C array") if raw.null?
      AlignedLibC.memset(raw, 0, bytes)
      raw.as(Pointer(T))
    end
  end
end
