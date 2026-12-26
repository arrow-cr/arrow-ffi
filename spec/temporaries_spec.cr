require "./spec_helper"
require "arrow-buffer/arrow/eager_gc"

# A batch that nothing else refers to may be collected while it is exported, together with
# its memory. Only optimised builds do so (`crystal spec --release`).

private module Temporary
  # Not inlined, or the caller may still have the address of the result on its stack.
  @[NoInline]
  def self.batch(pool : Arrow::MemoryPool) : Arrow::RecordBatch
    numbers = Arrow::Int64Array.from_nullable(Array(Int64?).new(300) { |i| i % 5 == 0 ? nil : i.to_i64 }, pool: pool)
    floats = Arrow::Float64Array.from_nullable(Array(Float64?).new(300) { |i| i % 7 == 0 ? nil : i / 4 }, pool: pool)
    decimals = Arrow::Decimal128Array.from_nullable(Array(Int128?).new(300) { |i| i % 5 == 0 ? nil : i.to_i128 }, 20, 2, pool: pool)
    flags = Arrow::BooleanArray.from_nullable(Array(Bool?).new(300) { |i| i % 5 == 0 ? nil : i % 3 == 0 }, pool: pool)
    texts = Arrow::Utf8ViewArray.from_nullable(Array(String?).new(300) { |i| i % 7 == 0 ? nil : "a value of some length #{i % 90}" }, pool: pool)
    columns = [numbers, floats, decimals, flags, texts] of Arrow::ColumnArray
    Arrow::RecordBatch.new(Arrow::Schema.new(columns.map_with_index { |column, i| Arrow::Field.new("c#{i}", column.data_type) }), columns)
  end

  @[NoInline]
  def self.export(pool : Arrow::MemoryPool, strings : Arrow::CDataInterface::StringLayout)
    Arrow::CDataInterface.export_batch(batch(pool), strings: strings)
  end

  # The columns of a batch whose memory belongs to the producer until the last of them is gone.
  @[NoInline]
  def self.import(pool : Arrow::MemoryPool, strings : Arrow::CDataInterface::StringLayout) : Array(Arrow::ColumnArray)
    schema, array = export(pool, strings)
    columns = Arrow::CDataInterface.import_batch(pointerof(schema), pointerof(array), move: true).columns
    Arrow::CDataInterface.release_schema(pointerof(schema))
    columns
  end
end

describe "Arrow::CDataInterface with temporary batches" do
  Arrow::CDataInterface::StringLayout.each do |strings|
    it "lends and takes over memory (#{strings})" do
      pool = Arrow::MemoryPool.new
      batch = Temporary.batch(pool)
      begin
        Arrow::EagerGC.run do
          batch.columns.each_with_index do |column, i|
            imported = Temporary.import(pool, strings)
            begin
              imported[i].value_equal?(column, ignore_labels: true).should be_true
            ensure
              imported.each(&.release)
            end
          end
        end
        Arrow.keep_alive(batch)
      ensure
        batch.release
      end
    end
  end
end
