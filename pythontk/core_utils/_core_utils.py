# !/usr/bin/python
# coding=utf-8
import contextlib
import functools
import inspect
import logging
import sys
import collections.abc
from typing import Any, Callable, Tuple, Union
from concurrent.futures import ThreadPoolExecutor

# from this package:
from pythontk.iter_utils._iter_utils import IterUtils
from pythontk.core_utils.help_mixin import HelpMixin


class CoreUtils(HelpMixin):
    """ """

    @staticmethod
    def cached_property(func: Callable) -> Any:
        """Decorator that converts a method with a single self argument into a property
        that runs the method only once and stores the result, returning the stored
        result on subsequent accesses.
        This is useful for expensive computations that don't change once computed.

        Parameters:
            func: Method to be converted into a cached property.

        Returns:
            A descriptor object that can be used as a decorator.
        """
        from functools import wraps

        attr_name = f"_cached_{func.__name__}"

        @property
        @wraps(func)
        def _cached_property(self: Any) -> Any:
            if not hasattr(self, attr_name):
                setattr(self, attr_name, func(self))
            return getattr(self, attr_name)

        return _cached_property

    @staticmethod
    def listify(func=None, arg_name=None, threading=False):
        """A decorator to make a function accept list-like arguments and return a list of results.

        Parameters:
            func (callable): The function to be decorated.
            arg_name (str): The name of the argument that should be listified. If None, the first argument is used.
            threading (bool): Whether to use multi-threading for processing the list.

        Returns:
            callable: A wrapper function that takes the same arguments as the original function.

        Example:
            ```
            @listify
            def my_function(x):
                return x * 2

            result = my_function([1, 2, 3])  # result will be [2, 4, 6]
            ```
        Notes:
            - If `threading` is True, the function uses a ThreadPoolExecutor to parallelize the operation.
            - The function raises a ValueError if the specified `arg_name` is not found in the function arguments.
        """
        if func is None:
            return lambda f: CoreUtils.listify(
                f, arg_name=arg_name, threading=threading
            )

        func_args = inspect.getfullargspec(func)
        arg_names = func_args.args
        defaults = func_args.defaults or []
        offset = "self" in arg_names or "cls" in arg_names
        arg_index = arg_names.index(arg_name) if arg_name else 1 if offset else 0
        arg_name = arg_name or arg_names[arg_index]
        arg_has_default = arg_name in arg_names[-len(defaults) :]

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            arg = kwargs.pop(
                arg_name, args[arg_index] if arg_index < len(args) else None
            )
            if arg is None and arg_has_default:
                default_value = defaults[arg_names.index(arg_name) - len(arg_names)]
                if default_value is not None:
                    raise ValueError("No argument provided")

            is_single_item = not isinstance(
                arg, collections.abc.Iterable
            ) or isinstance(arg, (str, bytes, bytearray))
            arg_list = [arg] if is_single_item else arg
            new_args = args[:arg_index] + (None,) + args[arg_index + 1 :]

            def apply_func(x):
                return func(
                    *(new_args[:arg_index] + (x,) + new_args[arg_index + 1 :]), **kwargs
                )

            # A scalar call has nothing to parallelize, so building a pool to map
            # one item through it is pure overhead — and not merely slow: spinning
            # a worker thread up and down per call, on a hot path like
            # ``format_path(one_path)``, eventually aborts the interpreter at
            # ``Thread.start()``. Gate on the flag rather than ``len(arg_list)``:
            # a genuine iterable may be lazy (generator/zip/map), which
            # ``executor.map`` accepts but ``len`` would raise on.
            if threading and not is_single_item:
                with ThreadPoolExecutor() as executor:
                    results = list(executor.map(apply_func, arg_list))
            else:
                results = [apply_func(x) for x in arg_list]

            return results[0] if is_single_item else results

        return wrapper

    @classmethod
    def format_return(cls, lst, orig=None):
        """Return the list element if the given iterable only contains a single element.
        If the list contains multiple elements, always return the full list.
        If the 'orig' arg is a multi-element type then the original format will always be returned.

        Parameters:
            lst (list): An iterable.
            orig (obj): Optionally; derive the return type form the original value.
                            ie. if it was a multi-value type; do not modify the return value.
        Returns:
            (obj/list) dependant on flags.
        """
        orig_was_iter = isinstance(orig, (list, tuple, set, dict, range))

        if (
            len(lst) == 1
            and not orig_was_iter
            and not isinstance(lst, (str, bytes, bytearray))
        ):
            return lst[0]

        return lst if orig_was_iter or len(lst) > 1 else None

    @staticmethod
    def set_attributes(obj, **attributes):
        """Set attributes for a given object.

        Every given attribute is set, including falsy values (``False``, ``0``,
        ``""``, ``None``) — the caller passed them explicitly.

        Parameters:
            obj (obj): The object to set attributes for.
            attributes (kwargs) = Attributes and their corresponding values as keyword args.
        """
        for attr, value in attributes.items():
            setattr(obj, attr, value)

    @staticmethod
    def get_attributes(obj, inc=[], exc=[]):
        """Get attributes for a given object.

        Parameters:
            obj (obj): The object to get the attributes of.
            inc (list): Attributes to include. All other will be omitted. Exclude takes dominance over include. Meaning, if the same attribute is in both lists, it will be excluded.
            exc (list): Attributes to exclude from the returned dictionay. ie. [u'Position',u'Rotation',u'Scale',u'renderable',u'isHidden',u'isFrozen',u'selected']

        Returns:
            (dict) {'string attribute': current value}
        """
        filtered = IterUtils.filter_list(obj.__dict__, inc, exc)
        return {attr: getattr(obj, attr) for attr in filtered}

    @staticmethod
    def has_attribute(cls, attr):
        """This function checks whether a class has a specific static attribute by using `inspect.getattr_static`.
        It does not invoke the class's `__getattr__` method, so it is useful for checking if an attribute is defined
        on the class itself, rather than on its instances.

        Parameters:
            cls (obj): The class to check for the attribute.
            attr (str): The name of the attribute to check.

        Returns:
            (bool) True if the class has the attribute, False otherwise.
        """
        import inspect

        try:
            inspect.getattr_static(cls, attr)
            return True
        except AttributeError:
            return False

    # Cache for get_derived_type: (obj_type, return_name, module, inc_tuple, exc_tuple, filter_by_base) -> result
    _derived_type_cache: dict = {}

    @staticmethod
    def get_derived_type(
        obj,
        return_name=False,
        module=None,
        include=[],
        exclude=[],
        filter_by_base_type=False,
    ):
        """Get the base class of a custom object.
        If the type is a standard object, the derived type will be that object's type.

        Parameters:
            obj (str/obj): Object or its objectName.
            return_name (bool): Return the class or the class name.
            module (str): The name of the base class module to check for.
            include (list): Object types to include. All other will be omitted. Exclude takes dominance over include. Meaning, if the same attribute is in both lists, it will be excluded.
            exclude (list): Object types to exclude.
            filter_by_base_type (bool): When using `include`, or `exclude`; Filter by base class name, or derived class name.

        Returns:
            (obj)(string)(None) class or class name if `return_name`. ie. 'DerivedClass' from a custom object with class name: 'CustomClass'
        """
        cache = CoreUtils._derived_type_cache
        cache_key = (
            type(obj),
            return_name,
            module,
            tuple(include) if include else (),
            tuple(exclude) if exclude else (),
            filter_by_base_type,
        )
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        for cls in obj.__class__.__mro__:
            if (
                not module
                or cls.__module__ == module
                or cls.__module__.split(".")[-1] == module
            ):
                if filter_by_base_type:
                    if cls.__base__ is None:
                        # `object` (MRO tail) has no base to filter by; skip it
                        # so an unmatched walk returns None per the docstring
                        # instead of raising AttributeError.
                        continue
                    derived_type = cls.__base__.__name__
                else:
                    derived_type = cls
                if derived_type in exclude:  # exclude takes dominance over include
                    continue
                if include and derived_type not in include:
                    continue
                if return_name:
                    # derived_type is already a name string when filter_by_base_type.
                    result = (
                        derived_type
                        if isinstance(derived_type, str)
                        else derived_type.__name__
                    )
                else:
                    result = derived_type
                cache[cache_key] = result
                return result

    @staticmethod
    @contextlib.contextmanager
    def teardown_guard(logger=None, what: str = "state"):
        """Run a restore step so that a failure is LOGGED, never raised.

        The one teardown policy for ``snapshot -> mutate -> restore`` scopes:
        a restore that raises inside a ``finally`` would mask the body's real
        error, but silently swallowing it (``except: pass``) hides a scene
        left half-restored. Wrap the restore call::

            try:
                yield
            finally:
                with CoreUtils.teardown_guard(logger, "shading network"):
                    restore()

        Parameters:
            logger: Where the warning goes (default: this module's logger).
            what: Named in the warning ("<what> not fully restored: ...").
        """
        try:
            yield
        except Exception as e:  # noqa: BLE001 — by contract, never re-raise
            (logger or logging.getLogger(__name__)).warning(
                f"{what} not fully restored: {e}"
            )

    @staticmethod
    @contextlib.contextmanager
    def deep_calls(most: int = 200_000):
        """Let calls nest *most* deep for the block, where Python stops them near 1,000.

        For work that calls itself once a level of data someone else made (a scene's
        hierarchy, a node tree), which is as deep as it is::

            with CoreUtils.deep_calls():
                land(scene)

        The limit it found is put back; one already higher stays. Before Python 3.12 a call
        that nests through C (a ``key=`` function, a ``__getattr__``) takes the process down
        at some thousands deep, where the limit would have raised: there, only for calls
        Python makes itself.
        """
        before = sys.getrecursionlimit()
        sys.setrecursionlimit(max(before, most))
        try:
            yield
        finally:
            sys.setrecursionlimit(before)

    CYCLEDICT = {}

    @classmethod
    def cycle(cls, sequence, name=None, query=False):
        """Toggle between numbers in a given sequence.
        Used for maintaining toggling sequences for multiple objects simultaniously.
        Each time this function is called, it returns the next number in the sequence
        using the name string as an identifier key.

        Parameters:
            sequence (list): sequence to cycle through. ie. [1,2,3].
            name (str): identifier. used as a key to get the sequence value from the dict.
            query (bool): Return the last-returned value without advancing the
                cycle. ``None`` if the cycle has never been advanced.

        Example:
            cycle([0,1,2,3,4], 'componentID')
        """
        seq = cls.CYCLEDICT.get(name)
        if query:  # read-only: never create or advance state.
            # The last-returned value sits at the end after each advance.
            return seq[-1] if seq else None
        if seq is None:
            cls.CYCLEDICT[name] = seq = list(sequence)

        value = seq[0]
        cls.CYCLEDICT[name] = seq[1:] + [value]
        return value

    @classmethod
    def are_similar(cls, a, b, tolerance=0.0):
        """Check if the two numberical values are within a given tolerance.
        Supports nested lists.

        Parameters:
            a (obj)(tuple): The first object(s) to compare.
            b (obj)(tuple): The second object(s) to compare.
            tolerance (float) = The maximum allowed variation between the values.

        Returns:
            (bool)

        Example:
            are_similar(1, 10, 9)" #returns: True
            are_similar(1, 10, 8)" #returns: False
        """

        def similar(x, y):
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                return abs(x - y) <= tolerance
            if isinstance(x, (list, set, tuple)):
                return cls.are_similar(x, y, tolerance)
            return x == y

        a_items = list(IterUtils.make_iterable(a))
        b_items = list(IterUtils.make_iterable(b))
        if len(a_items) != len(b_items):
            return False
        return all(map(similar, a_items, b_items))

    @staticmethod
    def randomize(lst, ratio=1.0):
        """Random elements from the given list will be returned with a quantity determined by the given ratio.
        A value of 0.5 will return 50% of the original elements in random order.

        Parameters:
            lst (tuple): A list to randomize.
            ratio (float) = A value of 0.0-1. (default: 100%) With 0 representing 0% and
                            1 representing 100% of the given elements returned in random order.
        Returns:
            (list)

        Example:
            randomize(range(10), 1.0) #returns: [8, 4, 7, 6, 0, 5, 9, 1, 3, 2]
            randomize(range(10), 0.5) #returns: [7, 6, 4, 2, 8]
        """
        import random

        lower, upper = 0.0, ratio if ratio <= 1 else 1.0  # end result range.
        normalized = lower + (upper - lower) * len(lst)  # returns a float value.
        randomized = random.sample(lst, int(normalized))

        return randomized

    @staticmethod
    def parse_method_args(args: Tuple) -> Tuple[Union[Any, None], Tuple]:
        """Parse method arguments to determine if the function is an instance method or static method.

        Parameters:
            args (Tuple): The arguments passed to the decorated function.

        Returns:
            Tuple[Union[Any, None], Tuple]: A tuple containing the instance (if applicable) and the remaining arguments.
        """
        if len(args) > 0 and inspect.ismethod(args[0]):
            instance = args[0]
            node_args = args[1:]
        else:
            instance = None
            node_args = args

        return instance, node_args


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

# -----------------------------------------------------------------------------
# Notes
# -----------------------------------------------------------------------------
