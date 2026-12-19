"""SPARQL store with interchangeable backends (local mirror | remote endpoint) and a result cache."""
from .core import QueryError, QueryResult, QueryTimeout, StoreError
from .engine import PREFIXES, Store, get_store, make_store, with_prefixes

__all__ = ["PREFIXES", "QueryError", "QueryResult", "QueryTimeout", "Store", "StoreError",
           "get_store", "make_store", "with_prefixes"]
