# docs:python
from ctypes import CDLL, c_bool, c_float

urgent = CDLL("target/release/libtriage_web.so").urgent
urgent.argtypes = [c_float, c_float, c_bool, c_bool]
urgent.restype = c_bool

print(urgent(60, 500, False, False))  # True
# docs:end

if __name__ == "__main__":
    from timeit import timeit

    calls = 1_000_000
    seconds = timeit(lambda: urgent(60, 500, False, False), number=calls)
    print(f"{seconds / calls * 1e9:.0f} ns per call")
