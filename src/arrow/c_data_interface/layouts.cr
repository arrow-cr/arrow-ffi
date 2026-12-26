require "arrow-array"
require "./foreign_memory"

# Import and export of fixed-size, list view, union, and run-end encoded arrays, and the
# type helpers all nested types share.
module Arrow
  module CDataInterface
    # Returns `dt` with `types` in place of its child types, keeping the names, nullability,
    # and metadata of its fields. Dictionary types have the index and value types as children.
    private def with_child_types(dt : DataType, types : Array(DataType)) : DataType
      return dt if types == dt.child_types
      if dt.dictionary?
        return DataType.new(TypeKind::Dictionary, child_types: types, keys_sorted: dt.keys_sorted?)
      end
      fields = types.map_with_index do |type, i|
        field = dt.child_field(i)
        Field.new(field.name, type, nullable: field.nullable?, metadata: field.metadata)
      end
      case dt.kind
      when .list?            then DataType.list(fields[0])
      when .list_view?       then DataType.list_view(fields[0])
      when .fixed_size_list? then DataType.fixed_size_list(fields[0], dt.fixed_list_size)
      when .struct?          then DataType.struct_type(fields)
      when .map?             then DataType.map(fields[0], fields[1], keys_sorted: dt.keys_sorted?)
      when .union?           then DataType.union(fields, dt.union_mode || UnionMode::Sparse, dt.union_type_ids)
      when .run_end_encoded? then DataType.run_end_encoded(fields[1], fields[0].data_type)
      else                        raise TypeError.new("#{dt} has no child types")
      end
    end

    # The fields of the C schema children of `dt`. Those of a map are one struct of its entries.
    private def exported_children(dt : DataType) : Array(Field)?
      return dt.child_fields unless dt.map?
      [Field.new("entries", DataType.struct_type(dt.child_fields || [] of Field), nullable: false)]
    end

    # Imports the `count` children of `cs` (any number if `nil`), unnamed ones as `names` say.
    private def import_child_fields(
      cs : ArrowCABI::ArrowSchema,
      label : String,
      names : Array(String),
      count : Int32? = names.size,
    ) : {Array(Field), Array(WireFieldInfo)}
      if count && cs.n_children != count
        raise SchemaError.new("Arrow #{label} schema must have #{count} #{count == 1 ? "child" : "children"}, got #{cs.n_children}")
      end
      size = cs.n_children.to_i32
      raise SchemaError.new("Arrow #{label} schema has null children pointer") if size > 0 && cs.children.null?
      fields = Array(Field).new(size)
      wires = Array(WireFieldInfo).new(size)
      size.times do |i|
        raise SchemaError.new("Arrow #{label} schema child #{i} is null") if cs.children[i].null?
        field, wire = import_field_with_wire(cs.children[i], names[i]? || "field_#{i}")
        fields << field
        wires << wire
      end
      {fields, wires}
    end

    # Imports the nested, non-dictionary type that format `fmt` (starting with `+`) names.
    private def import_nested_type(cs : ArrowCABI::ArrowSchema, fmt : String) : {DataType, WireFieldInfo}
      layout = WireLayout::Default
      case fmt
      when "+l", "+L", "+vl", "+vL"
        fields, wires = import_child_fields(cs, "List", ["item"])
        view = fmt.starts_with?("+v")
        layout = view ? WireLayout::LargeListView : WireLayout::LargeList if fmt.ends_with?('L')
        dt = view ? DataType.list_view(fields[0]) : DataType.list(fields[0])
      when "+s"
        fields, wires = import_child_fields(cs, "Struct", [] of String, nil)
        dt = DataType.struct_type(fields)
      when "+m"
        dt, wires = import_map_type(cs)
      when "+r"
        fields, wires = import_child_fields(cs, "RunEndEncoded", ["run_ends", "values"])
        dt = DataType.run_end_encoded(fields[1], fields[0].data_type)
      when .starts_with?("+w:")
        size = fmt.byte_slice(3).to_i32?
        raise SchemaError.new("Invalid Arrow FixedSizeList format #{fmt.inspect}") if size.nil? || size < 0
        fields, wires = import_child_fields(cs, "FixedSizeList", ["item"])
        dt = DataType.fixed_size_list(fields[0], size)
      when .starts_with?("+ud:"), .starts_with?("+us:")
        list = fmt.byte_slice(4)
        ids = list.empty? ? [] of Int8 : list.split(',').map do |id|
          id.to_i8? || raise SchemaError.new("Invalid Arrow Union format #{fmt.inspect}")
        end
        fields, wires = import_child_fields(cs, "Union", [] of String, ids.size)
        dt = DataType.union(fields, fmt.starts_with?("+ud") ? UnionMode::Dense : UnionMode::Sparse, ids)
      else
        raise UnsupportedError.new("Unsupported Arrow C Data Interface format #{fmt.inspect}")
      end
      {dt, WireFieldInfo.new(dt, layout, children: wires)}
    rescue ex : ::ArgumentError
      raise SchemaError.new("Invalid Arrow type of format #{fmt.inspect}: #{ex.message}", cause: ex)
    end

    private def import_map_type(cs : ArrowCABI::ArrowSchema) : {DataType, Array(WireFieldInfo)}
      entries, entries_wire = import_child_fields(cs, "Map", ["entries"])
      fields = entries[0].data_type.struct? ? entries[0].data_type.child_fields : nil
      unless fields && fields.size == 2
        raise SchemaError.new("Arrow Map entries must be a struct with 2 children, got #{entries[0].data_type}")
      end
      sorted = (cs.flags & ArrowCABI::ARROW_FLAG_MAP_KEYS_SORTED) != 0
      {DataType.map(fields[0], fields[1], keys_sorted: sorted), entries_wire}
    end

    # Whether importing keeps `dt`, which it does not for dictionaries with an index type
    # other than `Int32`.
    private def normalized?(dt : DataType) : Bool
      return false if dt.dictionary? && !dt.dict_index_type.kind.int32?
      types = dt.child_types
      types.nil? || types.all? { |type| normalized?(type) }
    end

    # Whether arrays of type `dt` hold references that importing does not check, so that
    # they need `ColumnArray#validate!`.
    private def checked_afterwards?(dt : DataType) : Bool
      kind = dt.kind
      return true if kind.list_view? || kind.union? || kind.run_end_encoded?
      types = dt.child_types
      !types.nil? && types.any? { |type| checked_afterwards?(type) }
    end

    # Releases `array` if it is not valid.
    private def checked(array : ColumnArray) : ColumnArray
      array.validate! if checked_afterwards?(array.data_type)
      array
    rescue ex
      array.release
      raise ex
    end

    private def import_fixed_size_binary(
      dt : DataType,
      bufs : Pointer(Void*),
      n_buffers : Int32,
      offset : Int32,
      len : Int32,
      validity : ValidityBitmap?,
      source : ImportSource,
    ) : FixedSizeBinaryArray
      width = dt.fixed_byte_width.to_i64
      raise SchemaError.new("Arrow #{dt} requires at least 2 buffers, got #{n_buffers}") unless n_buffers >= 2
      raise SchemaError.new("Arrow #{dt} missing values buffer") if len * width > 0 && bufs[1].null?
      Handles.collect do |handles|
        values = handles.add(source.buffer(bufs[1].as(Pointer(UInt8)) + offset * width, len * width, 1))
        FixedSizeBinaryArray.new(values, len, validity, dt)
      end
    end

    # Imports child `index` of `c_array` and returns `count` rows of it from `start` on, or all
    # of it if `count` is `nil`.
    private def import_child(
      c_array : Pointer(ArrowCABI::ArrowArray),
      index : Int32,
      dt : DataType,
      wires : Array(WireFieldInfo)?,
      source : ImportSource,
      start : Int64 = 0_i64,
      count : Int64? = nil,
    ) : ColumnArray
      children = c_array.value.children
      raise SchemaError.new("Arrow array has null child pointer #{index}") if children.null? || children[index].null?
      child = import_array_with_wire(children[index], dt, wires.try(&.[index]?), source)
      return child if count.nil? || (start == 0 && child.length == count)
      begin
        # Children may extend past the parent, e.g. for a sliced array.
        if child.length < start + count
          raise SchemaError.new("Arrow array child #{index} length (#{child.length}) < offset + length (#{start + count})")
        end
        child.slice(start.to_i32, count.to_i32)
      ensure
        child.release
      end
    end

    private def import_fixed_size_list(
      c_array : Pointer(ArrowCABI::ArrowArray),
      dt : DataType,
      wire : WireFieldInfo?,
      offset : Int32,
      len : Int32,
      validity : ValidityBitmap?,
      source : ImportSource,
    ) : FixedSizeListArray
      size = dt.fixed_list_size.to_i64
      Handles.collect do |handles|
        values = handles.add(import_child(c_array, 0, dt.list_element_type, wire.try(&.children), source, offset * size, len * size))
        FixedSizeListArray.new(values, dt.fixed_list_size, len, validity, with_child_types(dt, [values.data_type]))
      end
    end

    private def import_list_view(
      c_array : Pointer(ArrowCABI::ArrowArray),
      dt : DataType,
      wire : WireFieldInfo?,
      offset : Int32,
      len : Int32,
      validity : ValidityBitmap?,
      source : ImportSource,
    ) : ListViewArray
      bufs = c_array.value.buffers
      raise SchemaError.new("Arrow ListView requires at least 3 buffers, got #{c_array.value.n_buffers}") if c_array.value.n_buffers < 3
      raise SchemaError.new("Arrow ListView missing offsets or sizes buffer") if len > 0 && (bufs[1].null? || bufs[2].null?)
      large = wire.try(&.layout.large_list_view?) || false
      width = large ? sizeof(Int64) : sizeof(Int32)
      Handles.collect do |handles|
        offsets, sizes = {bufs[1], bufs[2]}.map do |buf|
          handles.add(source.buffer(buf.as(Pointer(UInt8)) + offset.to_i64 * width, len.to_i64 * width, width))
        end
        values = handles.add(import_child(c_array, 0, dt.list_element_type, wire.try(&.children), source))
        type = with_child_types(dt, [values.data_type])
        if large
          ListViewArray.from_large(offsets, sizes, values, len, validity, type, source.pool)
        else
          ListViewArray.new(offsets, sizes, values, len, validity, type)
        end
      end
    end

    private def import_union(
      c_array : Pointer(ArrowCABI::ArrowArray),
      dt : DataType,
      wire : WireFieldInfo?,
      offset : Int32,
      len : Int32,
      source : ImportSource,
    ) : UnionArray
      dense = dt.union_mode.try(&.dense?) || false
      types = dt.child_types || [] of DataType
      n_buffers = dense ? 2 : 1
      unless c_array.value.n_buffers == n_buffers
        raise SchemaError.new("Arrow #{dense ? "dense" : "sparse"} Union requires #{n_buffers} buffers, got #{c_array.value.n_buffers}")
      end
      bufs = c_array.value.buffers
      raise SchemaError.new("Arrow Union missing type ids buffer") if len > 0 && bufs[0].null?
      raise SchemaError.new("Arrow Union missing offsets buffer") if len > 0 && dense && bufs[1].null?
      Handles.collect do |handles|
        type_ids = handles.add(source.buffer(bufs[0].as(Pointer(UInt8)) + offset, len.to_i64, 1))
        if dense
          offsets = handles.add(source.buffer((bufs[1].as(Pointer(Int32)) + offset).as(Pointer(UInt8)), len.to_i64 * sizeof(Int32), sizeof(Int32)))
        end
        children = types.map_with_index do |type, i|
          # Sparse children are sliced like the union, dense ones are not.
          child = import_child(c_array, i, type, wire.try(&.children), source, offset.to_i64, dense ? nil : len.to_i64)
          handles.add(child).as(ColumnArray)
        end
        UnionArray.new(type_ids, children, len, with_child_types(dt, children.map(&.data_type)), offsets)
      end
    end

    private def import_run_end_encoded(
      c_array : Pointer(ArrowCABI::ArrowArray),
      dt : DataType,
      wire : WireFieldInfo?,
      offset : Int32,
      len : Int32,
      source : ImportSource,
    ) : RunEndEncodedArray
      Handles.collect do |handles|
        run_ends = handles.add(import_child(c_array, 0, dt.run_end_type, wire.try(&.children), source))
        values = handles.add(import_child(c_array, 1, dt.run_value_type, wire.try(&.children), source))
        RunEndEncodedArray.new(run_ends, values, len, offset, with_child_types(dt, [run_ends.data_type, values.data_type]))
      end
    end

    # Exports `{validity, offsets, sizes}`, sharing the bitmap if the others start as many
    # rows into their memory as it does.
    private def export_list_view_buffers(
      array : ListViewArray,
      arr : Pointer(ArrowCABI::ArrowArray),
    ) : {Pointer(Void*), Array(AlignedBuffer)?}
      bufs = alloc_c_array(Pointer(Void), 3)
      owned = nil
      bits = array.validity
      start = bits.try(&.bit_offset.to_i64) || 0_i64
      if bits && start * sizeof(Int32) > Math.min(array.offsets.byte_offset, array.sizes.byte_offset)
        repacked = repack_bitmap_to_zero_offset(bits)
        owned = [repacked]
        bufs[0] = repacked.data_ptr.as(Void*)
        start = 0_i64
      elsif bits
        bufs[0] = bits.buffer.data_ptr.as(Void*)
      end
      bufs[1] = (array.offsets.data_ptr - start * sizeof(Int32)).as(Void*)
      bufs[2] = (array.sizes.data_ptr - start * sizeof(Int32)).as(Void*)
      arr.value.offset = start
      arr.value.n_buffers = 3_i64
      arr.value.buffers = bufs
      {bufs, owned}
    rescue ex
      AlignedLibC.free(bufs.as(Void*)) if bufs
      raise ex
    ensure
      Arrow.keep_alive(repacked, array)
    end

    # Exports the bitmap of an array whose children start at its first row.
    private def export_validity_buffer(
      validity : ValidityBitmap?,
      arr : Pointer(ArrowCABI::ArrowArray),
    ) : {Pointer(Void*), Array(AlignedBuffer)?}
      bufs = alloc_c_array(Pointer(Void), 1)
      owned = nil
      if validity && validity.bit_offset != 0
        repacked = repack_bitmap_to_zero_offset(validity)
        owned = [repacked]
        bufs[0] = repacked.data_ptr.as(Void*)
      elsif validity
        bufs[0] = validity.buffer.data_ptr.as(Void*)
      end
      arr.value.n_buffers = 1_i64
      arr.value.buffers = bufs
      {bufs, owned}
    rescue ex
      AlignedLibC.free(bufs.as(Void*)) if bufs
      raise ex
    ensure
      Arrow.keep_alive(repacked, validity)
    end

    private def export_union_buffers(array : UnionArray, arr : Pointer(ArrowCABI::ArrowArray)) : Pointer(Void*)
      offsets = array.offsets
      count = offsets ? 2 : 1
      bufs = alloc_c_array(Pointer(Void), count)
      bufs[0] = array.type_ids.data_ptr.as(Void*)
      bufs[1] = offsets.data_ptr.as(Void*) if offsets
      arr.value.n_buffers = count.to_i64
      arr.value.buffers = bufs
      bufs
    ensure
      Arrow.keep_alive(array)
    end
  end
end
