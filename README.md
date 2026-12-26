# arrow-ffi

Zero-copy Apache Arrow C Data Interface and C Stream Interface FFI bindings (`Arrow::ArrowCABI`, `Arrow::CDataInterface`) for Crystal.

## Features

- **Standard Arrow C ABI Structs (`Arrow::ArrowCABI`):** Exact C-layout bindings for `ArrowSchema`, `ArrowArray`, and `ArrowArrayStream` (plus `ARROW_FLAG_NULLABLE`, `ARROW_FLAG_DICTIONARY_ORDERED`, and `ARROW_FLAG_MAP_KEYS_SORTED`) for zero-copy interchange with DuckDB, Arrow C++, Polars, PyArrow, and other C Data consumers/producers.
- **Schema & Metadata Bridge (`CDataInterface.export_schema`, `export_field`, `import_schema`, `import_field`, `release_schema`):** Encodes and decodes Arrow format strings (`format_for`, `data_type_from_format`) and binary key-value metadata (`encode_metadata`, `decode_metadata`) for every Arrow type, including `Float16`, all decimal, date, and time types, `FixedSizeBinary`, `ListView`, `FixedSizeList`, `Union`, and `RunEndEncoded`. Names, nullability, and metadata of nested fields are kept, so extension types survive.
- **Zero-Copy Array & Batch Export/Import (`export_array`, `import_array`, `export_batch`, `import_batch`, `import_batch_with_schema`, `release_array`):** Points exported `ArrowArray` buffers directly at 64-byte aligned off-GC `AlignedBuffer`s and pins retained handles in a thread-safe pin table (`live_export_pins`, `release_all_pins`) until the C `release` callback fires.
- **C Stream Interface (`export_stream`, `import_stream`, `import_stream_schema`, `import_stream_next`, `release_stream`):** Exports either an `Array(RecordBatch)` or a lazy `Proc(RecordBatch?)` producer as an unwind-safe `ArrowArrayStream`, and imports external C streams batch-by-batch or in full.

## Limits

- Exporting does not copy, except for dictionary keys declared narrower than `Int32` and with the option below.
- Strings and binary values are exported as `Utf8View` and `BinaryView`. For consumers that do not know views, pass `strings: :offsets` to every export function to get `Utf8` and `Binary` at every level, copied and limited to 2 GiB per array, or `strings: :large_offsets` for `LargeUtf8` and `LargeBinary`.
- Importing a stream, or an array or batch with `move: true`, borrows the producer's memory and calls its `release` once the last array using it is released. It still copies validity, booleans, 64-bit list offsets, dictionary keys other than `Int32` and `UInt32`, views of columns with nulls and buffers under 2 KiB, and builds views for strings that arrive with offsets. Borrowed memory does not count towards the pool.
- Importing without `move: true` copies everything into the given `MemoryPool` and leaves releasing the C structs to you.
- Importing raises for a dictionary key outside its dictionary, unless the row is null, for list views, unions, and run ends that point outside their children, and for views with a wrong prefix or non-zero padding.
- `import_batch` raises if the top-level struct array has null rows, because a `RecordBatch` cannot hold them.
- A consumer may use an exported stream and call any `release` from any thread, including those Crystal did not create. Calls from the latter are answered by service threads, which start with the first exported stream and then stay. Before that, memory released on such a thread is freed by the next use of this module.
- When a service thread asks a producer for a batch, the producer must not depend on fibers of an execution context whose threads are all blocked in the C function that reads the stream. Fibers it spawns itself run in a context of their own.
- With `-Dwithout_mt` or `-Dpreview_mt` there are no execution contexts, and reading an exported stream from a thread Crystal did not create fails with `EIO` and a message that says so.
- The 64-bit layouts (`LargeUtf8`, `LargeBinary`, `LargeList`, `LargeListView`) and strings with offsets are imported as the 32-bit list and view types, and dictionary indices as `Int32`. Lists with more than `Int32::MAX` child elements raise.
- `DataType` cannot hold metadata of dictionary values or a name for the entries of a map, so an extension type used as dictionary values is imported as its storage type, and map entries are exported as `entries`.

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

To take over the producer's memory instead of copying it, move the array into the batch:

```crystal
imported = Arrow::CDataInterface.import_batch(pointerof(c_schema), pointerof(c_array), pool: pool, move: true)
Arrow::CDataInterface.release_schema(pointerof(c_schema)) # `c_array` now belongs to `imported`.
imported.release
```

## Testing

```bash
crystal tool format --check src spec
crystal spec
crystal spec -Dexecution_context
crystal spec --release -Darrow_gc_stress # finds buffers used after they were garbage-collected
```

## License

MIT
