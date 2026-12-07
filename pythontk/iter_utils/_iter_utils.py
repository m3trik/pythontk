# !/usr/bin/python
# coding=utf-8
from collections.abc import Mapping
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    TYPE_CHECKING,
    Union,
)

if TYPE_CHECKING:  # numpy is an optional dep, imported inside the methods
    import numpy as np

# from this package:
from pythontk.core_utils.help_mixin import HelpMixin


class IterUtils(HelpMixin):
    """ """

    @staticmethod
    def make_iterable(x: Any, snapshot: bool = False) -> Iterable:
        """Convert the given object to an iterable, unless it's a string, bytes, or bytearray.

        Parameters:
            x (Any): The object to convert to an iterable.
            snapshot (bool): If True, return a list snapshot to avoid modification during iteration.

        Returns:
            Iterable: An iterable or snapshot of the input.
        """
        from collections.abc import Iterable as ABCIterable

        if x is None:
            return ()

        if isinstance(x, (str, bytes, bytearray)):
            return (x,)

        if isinstance(x, (map, filter, zip)):
            return list(x)

        if isinstance(x, ABCIterable):
            return list(x) if snapshot else x

        return (x,)

    @classmethod
    def nested_depth(cls, lst, typ=(list, set, tuple)):
        """Get the maximum nested depth of any sub-lists of the given list.
        If there is nothing nested, 0 will be returned.

        Parameters:
            lst (list): The list to check.
            typ (type)(tuple): The type(s) to include in the query.

        Returns:
            (int) 0 if none, else the max nested depth.
        """
        d = -1
        for i in lst:
            if isinstance(i, typ):
                d = max(cls.nested_depth(i, typ), d)
        return d + 1

    @classmethod
    def flatten(cls, lst, return_type: Optional[type] = None):
        """Flatten arbitrarily nested lists.

        Parameters:
            lst (list): A list with potentially nested lists.
            return_type (type, optional): If provided, cast the result to this type (e.g., list, tuple, set).

        Returns:
            (iterable or specified type): Flattened iterable or container of flattened values.
        """

        def _flatten_gen(x):
            for i in x:
                if isinstance(i, (list, tuple, set)):
                    yield from cls.flatten(i)
                else:
                    yield i

        result = _flatten_gen(lst)
        return return_type(result) if return_type else result

    @staticmethod
    def collapse_integer_sequence(lst, limit=None, compress=True, to_string=True):
        """Converts a list of integers into a compressed string representation of sequences.

        This function transforms a list of integers into a compressed representation where consecutive sequences are
        represented as 'start..end'. For example, [19, 22, 23, 24, 25, 26] is transformed to ['19', '22..26'].

        Parameters:
            lst (List[int]): A list of integers to compress.
            limit (Optional[int]): If set, limits the maximum length of the returned elements. If the list exceeds this length, it is truncated and '...' is appended.
            compress (bool): If True, trims redundant characters from the second half of a compressed range. E.g., ['19', '22-32', '1225-6'] instead of ['19', '22..32', '1225..1226']. Defaults to True.
            to_string (bool): If True, joins the list elements into a single string separated by ', '. Defaults to True.

        Returns:
            List[str] or str: The compressed representation of the input list as a list of strings or a single string.
        """
        ranges = []
        prev_x = None
        for x in map(str, lst):  # make sure the list is made up of strings.
            if not ranges:
                ranges.append([x])
            elif int(x) - prev_x == 1:
                ranges[-1].append(x)
            else:
                ranges.append([x])
            prev_x = int(x)

        if compress:  # style: ['19', '22-32', '1225-6']
            collapsed = [
                "-".join(
                    [
                        r[0],
                        r[-1][len(str(r[-1])) - len(str((int(r[-1]) - int(r[0])))) :],
                    ]  # find the difference and use that value to further trim redundant chars from the string
                    if len(r) > 1
                    else r
                )
                for r in ranges
            ]

        else:  # style: ['19', '22..32', '1225..1226']
            collapsed = ["..".join([r[0], r[-1]] if len(r) > 1 else r) for r in ranges]

        if limit and len(collapsed) > limit:
            limited_collapsed = collapsed[:limit]
            limited_collapsed.append("...")
            collapsed = limited_collapsed

        if to_string:
            collapsed = ", ".join(collapsed)

        return collapsed

    @staticmethod
    def bit_array_to_list(bit_array):
        """Convert a binary bit_array to a python list.

        Parameters:
            bit_array () = A bit array or list of bit arrays.

        Returns:
            (list) containing values of the indices of the on (True) bits.
        """
        if len(bit_array):
            if not isinstance(bit_array[0], bool):  # list of bitArrays: flatten
                lst = []
                for array in bit_array:
                    lst.append([i + 1 for i, bit in enumerate(array) if bit == 1])
                return [bit for array in lst for bit in array]

            return [i + 1 for i, bit in enumerate(bit_array) if bit == 1]

    @staticmethod
    def insert_into_dict(
        original_dict: Dict[Any, Any],
        key: Any,
        value: Any,
        index: int = 0,
        in_place: bool = False,
    ) -> Dict[Any, Any]:
        """Insert a key-value pair at a specified index in a dictionary.

        This function inserts a key-value pair at the specified index in the dictionary.
        It can either create a new dictionary or modify the original one in place based
        on the `in_place` parameter.

        Parameters:
            original_dict (Dict[Any, Any]): The original dictionary to modify or copy.
            key (Any): The key of the new key-value pair to insert.
            value (Any): The value of the new key-value pair to insert.
            index (int, optional): The index at which to insert the key-value pair.
                Defaults to 0.
            in_place (bool, optional): If True, the original dictionary is modified in place.
                If False, a new dictionary is created. Defaults to False.

        Returns:
            Dict[Any, Any]: The modified dictionary with the new key-value pair inserted.

        Raises:
            IndexError: If the specified index is out of range.

        Example:
            >>> original_dict = {'b': 2, 'c': 3}
            >>> new_dict = insert_into_dict_at_index(original_dict, 'a', 1)
            >>> print(new_dict)
            {'a': 1, 'b': 2, 'c': 3}
            >>> insert_into_dict_at_index(original_dict, 'd', 4, 2, in_place=True)
            >>> print(original_dict)
            {'b': 2, 'c': 3, 'd': 4}
        """
        if not (0 <= index <= len(original_dict)):
            raise IndexError("Index out of range")

        items = list(original_dict.items())
        items.insert(index, (key, value))

        if in_place:
            original_dict.clear()
            original_dict.update(items)
            return original_dict
        else:
            return dict(items)

    @staticmethod
    def values_at(data: Any, path: Sequence[Any]) -> Iterator[Any]:
        """The values at *path* in nested mappings and lists -- a decoded JSON
        payload, say: each step is a key into a mapping, ``"*"`` every item of
        a list. A step that does not apply (a key a mapping lacks, ``"*"`` on
        anything but a list, a key into anything but a mapping) finds nothing
        there, never an error.

        Parameters:
            data: The structure to walk.
            path: The steps, outermost first; an empty path finds *data*.

        Returns:
            Iterator: The values found, in document order.

        Example:
            >>> payload = {"objects": [{"name": "a"}, {"name": "b"}, {}]}
            >>> list(IterUtils.values_at(payload, ("objects", "*", "name")))
            ['a', 'b']
        """
        found = [data]
        for step in path:
            reached = []
            for value in found:
                if step == "*":
                    if isinstance(value, list):
                        reached.extend(value)
                elif isinstance(value, Mapping) and step in value:
                    reached.append(value[step])
            found = reached
        yield from found

    @classmethod
    def map_at(cls, data: Any, path: Sequence[Any], change: Callable[[Any], Any]) -> Any:
        """*data* with each value at *path* (:meth:`values_at`) put through
        *change*, in a copy that shares every part the path does not reach;
        *data* itself where it reaches nothing.

        Parameters:
            data: The structure to walk, never changed.
            path: The steps, outermost first, ``"*"`` every item of a list.
            change: ``change(value)``: what stands there in the copy.

        Example:
            >>> IterUtils.map_at({"objects": [{"name": "a"}, {}]}, ("objects", "*", "name"), str.upper)
            {'objects': [{'name': 'A'}, {}]}
        """
        if not path:
            return change(data)
        step, rest = path[0], path[1:]
        if step == "*":
            if not isinstance(data, list):
                return data
            items = [cls.map_at(item, rest, change) for item in data]
            return items if any(a is not b for a, b in zip(items, data)) else data
        if not isinstance(data, Mapping) or step not in data:
            return data
        value = cls.map_at(data[step], rest, change)
        return data if value is data[step] else {**data, step: value}

    @staticmethod
    def rindex(itr, item):
        """Get the index of the first item to match the given item
        starting from the back (right side) of the list.

        Parameters:
            itr (iter): An iterable.
            item () = The item to get the index of.

        Returns:
            (int) -1 if element not found.
        """
        return next(iter(i for i in range(len(itr) - 1, -1, -1) if itr[i] == item), -1)

    @staticmethod
    def indices(itr, value):
        """Get the index of each element of a list matching the given value.

        Parameters:
            itr (iter): An iterable.
            value () = The search value.

        Returns:
            (generator)
        """
        return (i for i, v in enumerate(itr) if v == value)

    @staticmethod
    def remove_duplicates(lst, trailing=True):
        """Removes duplicate entries from a list while maintaining the original order of the remaining items.
        Allows for the choice between preserving the first or the last occurrences of each item.

        Parameters:
            lst (list): The list from which duplicate elements are to be removed.
            trailing (bool): Specifies the strategy for which occurrences to keep:
                             - True (default): Keeps the first occurrence of each item and removes subsequent duplicates.
                             - False: Keeps the last occurrence of each item by removing earlier duplicates.
        Returns:
            list: A new list with duplicates removed, preserving either the first or last occurrences of each item based on the `trailing` parameter.

        Example:
            >>> remove_duplicates([1, 2, 2, 3, 4, 2, 1, 5])
            [1, 2, 3, 4, 5]
            >>> remove_duplicates([1, 2, 2, 3, 4, 2, 1, 5], trailing=False)
            [3, 4, 2, 1, 5]
        """
        try:
            if trailing:
                return list(dict.fromkeys(lst))
            else:
                return list(dict.fromkeys(lst[::-1]))[::-1]
        except TypeError:  # Fallback for unhashable types
            seen = []
            result = []
            # Use reversed list if trailing is False to preserve the last occurrence
            items = reversed(lst) if not trailing else lst

            for item in items:
                if item not in seen:
                    seen.append(item)
                    result.append(item)

            # Reverse the result list if we were preserving the last occurrences
            if not trailing:
                result.reverse()

            return result

    @staticmethod
    def filter_results(func: Callable) -> Callable:
        """Decorator to filter the results of a function that returns a list or dictionary.

        This decorator can be applied to functions that return a list or a dictionary. It will
        filter the results based on inclusion and exclusion criteria using `filter_list`
        for lists and `filter_dict` for dictionaries.

        Returns:
            Callable: The decorated function with filtering applied to its result.
        """
        import functools
        import inspect

        @functools.wraps(func)
        def wrapper_filter_results(*args, **kwargs) -> Any:
            # Extract filtering arguments
            filter_keys_list = inspect.signature(IterUtils.filter_list).parameters
            filter_keys_dict = inspect.signature(IterUtils.filter_dict).parameters

            filter_args_list = {
                key: kwargs.pop(key, None) for key in filter_keys_list if key in kwargs
            }
            filter_args_dict = {
                key: kwargs.pop(key, None) for key in filter_keys_dict if key in kwargs
            }

            # Call the original function with remaining kwargs
            result = func(*args, **kwargs)

            # Determine the type of the result and apply appropriate filtering
            if isinstance(result, list):
                filtered_result = IterUtils.filter_list(result, **filter_args_list)
            elif isinstance(result, dict):
                # filter_args_dict supplies keys/values; filter_args_list supplies
                # inc/exc/map_func/etc., which filter_dict forwards to filter_list.
                filtered_result = IterUtils.filter_dict(
                    result, **{**filter_args_dict, **filter_args_list}
                )
            else:
                raise TypeError(
                    f"Unsupported result type: {type(result)}. Only list and dict are supported."
                )

            return filtered_result

        return wrapper_filter_results

    @classmethod
    def filter_list(
        cls,
        lst: List,
        inc: Optional[Union[str, List]] = None,
        exc: Optional[Union[str, List]] = None,
        map_func: Optional[Callable] = None,
        check_unmapped: bool = False,
        nested_as_unit: bool = False,
        basename_only: bool = False,
        ignore_case: bool = False,
        delimiter: str = ",",
        match_all: bool = False,
        negate_prefix: Optional[str] = None,
    ) -> List:
        """Filters the given list based on inclusion/exclusion criteria using shell-style wildcards. This method can also apply
        the filter to nested structures like lists, tuples, or sets. If 'nested_as_unit' is True, then the entire structure is
        considered as a single unit for inclusion or exclusion based on whether any of its elements match the criteria.

        Parameters:
            lst (list): The list to filter.
            inc (str/list, optional): The pattern(s) or object(s) to include.
                Each item can be a string or integer. Strings can include shell-style wildcards:
                    - '*': Matches any sequence of characters (including none).
                    - '?': Matches any single character.
                    - '[seq]': Matches any character in 'seq'.
                    - '[!seq]': Matches any character not in 'seq'.
                If provided, only items that match any pattern or object in this list are included in the result.
            exc (str/list, optional): The pattern(s) or object(s) to exclude.
                Each item can be a string or integer. Supports the same wildcards as 'inc'.
                If an item matches any pattern or object in this list, it is excluded from the result.
            map_func (callable, optional): The function to apply on each item in the list before matching.
                This function should accept a single argument and return a new value. If the function raises an exception,
                it is ignored, and the original item is used instead for matching.
            check_unmapped (bool, optional): Whether to perform matching checks on the original items if `map_func` is used.
                If True and `map_func` is provided, the function will check both the transformed (mapped) and the original (unmapped)
                items against the inclusion and exclusion criteria. If either the transformed or the original item matches the criteria,
                the original item is included or excluded in the result accordingly. Defaults to False.
            nested_as_unit (bool, optional): Whether to consider the entire nested structure as a single entity for filtering.
                If True, the entire nested structure will be included or excluded if any of its elements match the inclusion or exclusion criteria.
            basename_only (bool, optional): Use only the base name of the file paths when filtering.
            ignore_case (bool, optional): If True, the matching will be case-insensitive.
                This applies to string patterns in both `inc` and `exc` lists.
            delimiter (str or tuple, optional): Character(s) to split pattern strings on for multi-pattern support.
                Can be a single string or a tuple of strings for multiple delimiters.
                If `inc` or `exc` is a string containing any delimiter, it will be automatically split
                into multiple patterns. Whitespace around patterns is automatically stripped.
                Defaults to ',' (comma). Examples:
                    - "*.ma, *.mb" becomes ["*.ma", "*.mb"]
                    - "test_*; backup_*" with delimiter=';' becomes ["test_*", "backup_*"]
                    - "*.ma, *.mb; *.fbx" with delimiter=(',', ';') becomes ["*.ma", "*.mb", "*.fbx"]
            match_all (bool, optional): If True, an item must match ALL inclusion patterns to be included
                (AND logic). If False (default), an item is included if it matches ANY pattern (OR logic).
                This is useful for filtering with multiple criteria like "*_module.ma" AND "ASSET*".
            negate_prefix (str, optional): If set, any *string* inclusion pattern beginning with this
                prefix is treated as an exclusion: the prefix is stripped and the remainder is appended
                to `exc`. This lets a single query stream carry both include and exclude terms — e.g. with
                ``negate_prefix="!"``, ``inc="*contains*, !*exclude*"`` keeps items matching ``*contains*``
                while dropping any matching ``*exclude*``. Default None (no special handling — a literal
                leading prefix is matched verbatim). The split happens after delimiter splitting, so it
                composes with multi-pattern strings; ``match_all`` still applies to the remaining includes.

        Returns:
            list: The filtered list.
        """
        import re
        from fnmatch import fnmatchcase
        from os.path import basename

        # Early exit for empty list
        if not lst:
            return []

        # Handle multi-pattern strings with delimiter(s)
        def split_by_delimiters(text, delims):
            """Split text by one or more delimiters."""
            if isinstance(delims, tuple):
                # Build regex pattern to split on any delimiter
                pattern = "|".join(re.escape(d) for d in delims)
                return [p.strip() for p in re.split(pattern, text) if p.strip()]
            elif delims in text:
                return [p.strip() for p in text.split(delims) if p.strip()]
            return None  # No split needed

        if isinstance(inc, str):
            split_inc = split_by_delimiters(inc, delimiter)
            if split_inc is not None:
                inc = split_inc
        if isinstance(exc, str):
            split_exc = split_by_delimiters(exc, delimiter)
            if split_exc is not None:
                exc = split_exc

        inc = list(cls.make_iterable(inc))
        exc = list(cls.make_iterable(exc))

        # Inline negation: move prefix-tagged include patterns to the exclude set,
        # so one query stream (e.g. "*keep*, !*drop*") carries both. Done before
        # the empty-filter early-exit so a query of only negated terms still
        # excludes. The remainder is stripped so "! *drop*" (a space after the
        # marker) still excludes "*drop*" rather than a never-matching " *drop*"
        # pattern — matches uitk's FilterOption.to_patterns. Empty remainders (a
        # bare prefix, or prefix + whitespace) are dropped.
        if negate_prefix:
            negated, kept = [], []
            for p in inc:
                if isinstance(p, str) and p.startswith(negate_prefix):
                    remainder = p[len(negate_prefix) :].strip()
                    if remainder:
                        negated.append(remainder)
                else:
                    kept.append(p)
            inc = kept
            exc = exc + negated

        # Early exit: no filters means return original list
        if not inc and not exc:
            return list(lst)

        # Pre-process patterns for case-insensitive matching
        # Separate string patterns (for fnmatch) from non-string patterns (for equality)
        if ignore_case:
            inc_str = [p.lower() for p in inc if isinstance(p, str)]
            inc_other = [p for p in inc if not isinstance(p, str)]
            exc_str = [p.lower() for p in exc if isinstance(p, str)]
            exc_other = [p for p in exc if not isinstance(p, str)]
        else:
            inc_str = [p for p in inc if isinstance(p, str)]
            inc_other = [p for p in inc if not isinstance(p, str)]
            exc_str = [p for p in exc if isinstance(p, str)]
            exc_other = [p for p in exc if not isinstance(p, str)]

        has_inc = bool(inc)
        has_exc = bool(exc)

        def match_single_pattern(item_str, pattern):
            """Check if item matches a single pattern."""
            if isinstance(pattern, str):
                return fnmatchcase(
                    item_str, pattern.lower() if ignore_case else pattern
                )
            else:
                # For non-string patterns, compare with original item
                return False  # Will be handled separately

        def match_patterns(item, str_patterns, other_patterns, require_all=False):
            """Check if item matches patterns. Returns True based on require_all mode."""
            # Prepare item string once
            item_str = basename(str(item)) if basename_only else str(item)
            if ignore_case:
                item_str = item_str.lower()

            if require_all:
                # AND logic: must match ALL patterns
                # Check all string patterns
                for pattern in str_patterns:
                    if not fnmatchcase(item_str, pattern):
                        return False
                # Check all non-string patterns with equality
                for pattern in other_patterns:
                    if item != pattern:
                        return False
                # If we have patterns, we matched all; if no patterns, consider it a match
                return bool(str_patterns or other_patterns)
            else:
                # OR logic: match ANY pattern (original behavior)
                # Check string patterns with fnmatch
                for pattern in str_patterns:
                    if fnmatchcase(item_str, pattern):
                        return True
                # Check non-string patterns with equality
                for pattern in other_patterns:
                    if item == pattern:
                        return True
                return False

        def check_item(item):
            """Determine if an item should be included in the result."""
            try:
                mapped_item = map_func(item) if map_func is not None else item
            except Exception:
                mapped_item = item

            # Check exclusion first (fail fast) - exclusion always uses OR logic
            if has_exc and match_patterns(
                mapped_item, exc_str, exc_other, require_all=False
            ):
                return False

            # Check inclusion with match_all parameter
            if not has_inc or match_patterns(
                mapped_item, inc_str, inc_other, require_all=match_all
            ):
                return True

            # Check unmapped if enabled
            if check_unmapped:
                if (
                    not has_inc
                    or match_patterns(item, inc_str, inc_other, require_all=match_all)
                ) and not (
                    has_exc
                    and match_patterns(item, exc_str, exc_other, require_all=False)
                ):
                    return True

            return False

        result = []
        for original_item in lst:
            if isinstance(original_item, (list, tuple, set)):
                if nested_as_unit:
                    match_inc = match_exc = False
                    for i in original_item:
                        if not match_inc and check_item(i):
                            match_inc = True
                        if (
                            not match_exc
                            and has_exc
                            and match_patterns(i, exc_str, exc_other, require_all=False)
                        ):
                            match_exc = True
                        # Early exit if we've determined both
                        if match_inc and match_exc:
                            break
                    if match_inc and not match_exc:
                        result.append(original_item)
                else:
                    filtered_sublist = cls.filter_list(
                        original_item,
                        inc,
                        exc,
                        map_func,
                        check_unmapped,
                        nested_as_unit,
                        basename_only,
                        ignore_case,
                        delimiter,
                        match_all,
                    )
                    if filtered_sublist:
                        result.append(type(original_item)(filtered_sublist))
            else:
                if check_item(original_item):
                    result.append(original_item)

        return result

    @classmethod
    def filter_dict(
        cls, dct: Dict, keys: bool = False, values: bool = False, **kwargs
    ) -> Dict:
        """Filter the given dictionary.
        Extends `filter_list` to operate on either the given dict's keys or values.

        Parameters:
            dct (dict): The dictionary to filter.
            keys (bool): Filter the dictionary keys.
            values (bool): Filter the dictionary values.
            **kwargs: Additional arguments to pass to the filter_list method.

        Returns:
            (dict)

        Example:
            dct = {1:'1', 'two':2, 3:'three'}
            filter_dict(dct, exc='*t*', values=True) #returns: {1: '1', 'two': 2}
            filter_dict(dct, exc='t*', keys=True) #returns: {1: '1', 3: 'three'}
            filter_dict(dct, exc=1, keys=True) #returns: {'two': 2, 3: 'three'}
        """
        if not dct:
            return {}

        if keys:
            filtered_keys = cls.filter_list(list(dct.keys()), **kwargs)
            # Use set for O(1) lookup when possible
            try:
                filtered_keys_set = set(filtered_keys)
                dct = {k: v for k, v in dct.items() if k in filtered_keys_set}
            except TypeError:  # Unhashable keys
                dct = {k: dct[k] for k in filtered_keys}

        if values:
            filtered_values = cls.filter_list(list(dct.values()), **kwargs)
            # Use set for O(1) lookup when possible
            try:
                filtered_values_set = set(filtered_values)
                dct = {k: v for k, v in dct.items() if v in filtered_values_set}
            except TypeError:  # Unhashable values
                dct = {k: v for k, v in dct.items() if v in filtered_values}

        return dct

    @staticmethod
    def split_list(lst, into):
        """Split a list into parts.

        Parameters:
            into (str): Split the list into parts defined by the following:
                '<n>parts' - Split the list into n parts.
                        ex. 2 returns:  [[1, 2, 3, 5], [7, 8, 9]] from [1,2,3,5,7,8,9]
                '<n>parts+' - Split the list into n equal parts with any trailing remainder.
                        ex. 2 returns:  [[1, 2, 3], [5, 7, 8], [9]] from [1,2,3,5,7,8,9]
                '<n>chunks' - Split into sublists of n size.
                        ex. 2 returns: [[1,2], [3,5], [7,8], [9]] from [1,2,3,5,7,8,9]
                'contiguous' - The list will be split by contiguous numerical values.
                        ex. 'contiguous' returns: [[1,2,3], [5], [7,8,9]] from [1,2,3,5,7,8,9]
                'range' - The values of 'contiguous' will be limited to the high and low end of each range.
                        ex. 'range' returns: [[1,3], [5], [7,9]] from [1,2,3,5,7,8,9]
        Returns:
            (list)
        """
        from string import digits, ascii_letters, punctuation

        mode = into.lower().lstrip(digits)
        digit = into.strip(ascii_letters + punctuation)
        n = int(digit) if digit else None

        if n:
            if mode == "parts":
                # Floor at 1 so an empty list doesn't produce a zero range()
                # step (ValueError) — mirrors the "parts+" guard below.
                n = max(1, len(lst) * -1 // n * -1)  # ceil
            elif mode == "parts+":
                n = max(
                    1, len(lst) // n
                )  # floor divisor at 1 so short lists don't crash
            return [lst[i : i + n] for i in range(0, len(lst), n)]

        elif mode == "contiguous" or mode == "range":
            from itertools import groupby
            from operator import itemgetter

            try:
                contiguous = [
                    list(map(itemgetter(1), g))
                    for k, g in groupby(enumerate(lst), lambda x: int(x[0]) - int(x[1]))
                ]
            except ValueError as error:
                print(
                    "{} in split_list\n\t# Error: {} #\n\t{}".format(
                        __file__, error, lst
                    )
                )
                return lst
            if mode == "range":
                return [[i[0], i[-1]] if len(i) > 1 else (i) for i in contiguous]
            return contiguous

    @staticmethod
    def find_flat_interior_indices(values, value_tolerance=1e-5):
        """Return indices of redundant interior keys in flat segments.

        A flat segment is a run of 3+ consecutive keys whose values all
        fall within *value_tolerance*.  Interior keys of such segments
        are redundant because the boundary pair alone reproduces the
        constant value.

        Parameters:
            values: Array-like of numeric values (converted to numpy array).
            value_tolerance: Max deviation from the run's FIRST value for a key to belong to that flat segment.

        Returns:
            Tuple of ``(remove_indices, seg_starts, seg_lasts)`` where
            *remove_indices* is a numpy int array of interior positions,
            *seg_starts*/*seg_lasts* are the boundary arrays.  All three
            are empty arrays when no flat segments are found.
        """
        import numpy as np

        values = np.asarray(values, dtype=float)
        empty = (
            np.array([], dtype=int),
            np.array([], dtype=int),
            np.array([], dtype=int),
        )
        if len(values) < 3:
            return empty

        # A run needs at least one ADJACENT pair inside the band, so a curve
        # with no such pair -- every smooth per-frame bake -- is rejected by
        # one vectorized pass. The scan below used to slice the whole tail
        # at every index (O(n^2) numpy calls): 5.9 ms per 1134-key smooth
        # curve, over thousands of curves per optimize pass.
        n = len(values)
        near = np.abs(np.diff(values)) < value_tolerance
        if not near.any():
            return empty

        # Flatness is measured against the RUN'S FIRST VALUE, exactly as
        # documented -- NOT against the previous sample. Adjacent-diff
        # flatness let values CREEP: a slow excursion that returns to its
        # start (sub-tolerance per step, endpoints equal) read as one flat
        # run while its interior wandered far past the tolerance, and
        # every interior key was deleted. Being a ratio-free value test,
        # the creep was unit-independent -- degrees and meters alike --
        # and compounded down joint chains into centimeter-scale drift in
        # shipped exports. Banding from the first value subsumes the old
        # endpoint-span guard (the last member is checked like any other).
        # ``near`` only says where a run CAN start; the band test decides
        # where it ends. Scalar work on plain floats: O(n) in total.
        vals = values.tolist()
        seg_start_list = []
        seg_last_list = []
        i = 0
        while i < n - 2:
            if not near[i]:  # values[i+1] already leaves the band: no run here
                i += 1
                continue
            base = vals[i]
            j = i + 1
            while j < n and abs(vals[j] - base) < value_tolerance:
                j += 1
            # Run covers keys i .. j-1 (all within the band of values[i]).
            if j - 1 - i >= 2:
                seg_start_list.append(i)
                seg_last_list.append(j - 1)
                i = j - 1  # the run's last key may start the next run
            else:
                i += 1

        seg_starts = np.asarray(seg_start_list, dtype=int)
        seg_lasts = np.asarray(seg_last_list, dtype=int)

        if len(seg_starts) == 0:
            return empty

        remove_indices = np.concatenate(
            [np.arange(s + 1, last) for s, last in zip(seg_starts, seg_lasts)]
        )
        if len(remove_indices) == 0:
            return empty

        return remove_indices, seg_starts, seg_lasts

    @staticmethod
    def find_extrema_indices(
        values: Sequence[float], value_tolerance: float = 1e-5
    ) -> "np.ndarray":
        """Return the indices that define a sampled curve's shape.

        The kept set is: both endpoints, every local peak/valley, and both
        boundaries of every flat run (a hold).  Everything else is a
        monotone tween or a flat-run interior and is reproducible from
        its neighbors, so it is dropped.  This is the key-selection half
        of a reduce-to-extremes pass -- pair it with
        :meth:`MathUtils.fit_hermite_slopes` to restore the tangents.

        Parameters:
            values: Array-like of numeric samples in time order.
            value_tolerance: Consecutive samples closer than this are treated
                as equal (a flat step), so sub-tolerance jitter on a hold
                never spawns keys.

        Returns:
            numpy int array of indices into *values*, ascending.
        """
        import numpy as np

        values = np.asarray(values, dtype=float)
        n = len(values)
        if n <= 2:
            return np.arange(n)

        diffs = np.diff(values)
        step = np.sign(diffs)
        step[np.abs(diffs) < value_tolerance] = 0
        # An interior sample is shape-defining when the direction of travel
        # changes across it: +/- (peak, valley), +/0 or 0/+ (hold boundary).
        changes = step[1:] != step[:-1]
        keep = np.concatenate(([True], changes, [True]))
        return np.nonzero(keep)[0]


# --------------------------------------------------------------------------------------------

if __name__ == "__main__":
    pass

# --------------------------------------------------------------------------------------------
# Notes
# --------------------------------------------------------------------------------------------
