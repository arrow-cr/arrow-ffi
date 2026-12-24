# arrow-ffi

Zero-copy Apache Arrow C Data Interface and C Stream Interface FFI bindings (`Arrow::ArrowCABI`, `Arrow::CDataInterface`) for Crystal.

## Features

- **Standard Arrow C ABI Structs (`Arrow::ArrowCABI`):** Exact C-layout bindings for `ArrowSchema`, `ArrowArray`, and `ArrowArrayStream` (plus `ARROW_FLAG_NULLABLE`, `ARROW_FLAG_DICTIONARY_ORDERED`, and `ARROW_FLAG_MAP_KEYS_SORTED`) for zero-copy interchange with DuckDB, Arrow C++, Polars, PyArrow, and other C Data consumers/producers.
- **Schema & Metadata Bridge (`CDataInterface.export_schema`, `export_field`, `import_schema`, `import_field`, `release_schema`):** Encodes and decodes Arrow format strings (`format_for`, `data_type_from_format`) and binary key-value metadata (`encode_metadata`, `decode_metadata`) across primitives, temporal types, `Decimal128`, `Interval`, `Utf8View`/`BinaryView`, standard `Utf8`/`LargeUtf8`/`Binary`/`LargeBinary`, `List`, `Struct`, `Map`, and `Dictionary`.
- **Zero-Copy Array & Batch Export/Import (`export_array`, `import_array`, `export_batch`, `import_batch`, `import_batch_with_schema`, `release_array`):** Points exported `ArrowArray` buffers directly at 64-byte aligned off-GC `AlignedBuffer`s and pins retained handles in a thread-safe pin table (`live_export_pins`, `release_all_pins`) until the C `release` callback fires.
- **C Stream Interface (`export_stream`, `import_stream`, `import_stream_schema`, `import_stream_next`, `release_stream`):** Exports either an `Array(RecordBatch)` or a lazy `Proc(RecordBatch?)` producer as an unwind-safe `ArrowArrayStream`, and imports external C streams batch-by-batch or in full.

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  arrow-ffi:
    github: arrow-cr/arrow-ffi
    version: ~> 1.0.0
```

## Quick Example

```crystal
require "arrow-ffi"

pool = Arrow::MemoryPool.new
schema = Arrow::Schema.new([
  Arrow::Field.new("id", Arrow::DataType.int64, nullable: false),
  Arrow::Field.new("label", Arrow::DataType.utf8_view, nullable: true),
])

batch = Arrow::RecordBatch.new(schema, [
  Arrow::Int64Array.from_values([1_i64, 2_i64, 3_i64], pool: pool),
  Arrow::Utf8ViewArray.from_nullable(["alpha", nil, "gamma"], pool: pool),
] of Arrow::ColumnArray)

# Zero-copy export to Arrow C Data Interface structs
c_schema, c_array = Arrow::CDataInterface.export_batch(batch, pool: pool)

# Import back from C structs (or pass pointers to DuckDB / Arrow C++ / Polars)
imported = Arrow::CDataInterface.import_batch(pointerof(c_schema), pointerof(c_array), pool: pool)
puts "Imported #{imported.row_count} rows: #{imported["label"].as(Arrow::Utf8ViewArray).to_a}"

# Always invoke the C release callbacks and release Crystal batches
Arrow::CDataInterface.release_array(pointerof(c_array))
Arrow::CDataInterface.release_schema(pointerof(c_schema))
imported.release
batch.release
pool.trim_cache
```

## Testing

```bash
crystal tool format --check src spec
crystal spec
crystal spec -Dexecution_context
```

## License

MIT
