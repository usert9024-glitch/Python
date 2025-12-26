# Import standard libraries
from typing import Union, List, Dict, Tuple, Optional, Any
from datetime import datetime
import re
from collections import Counter

# Import external libraries
import numpy as np
from scipy import stats, special, spatial
import sympy

class Calculator:
    """
    Advanced Calculator supporting basic, scientific, statistical, and complex operations.
    Refactored to use NumPy and SciPy for efficiency.
    """
    def __init__(self, precision: int = 2):
        self._history: List[str] = []
        self._memory: float = 0.0
        self._precision: int = precision
        self._constants: Dict[str, float] = {
            'pi': np.pi,
            'e': np.e,
            'golden_ratio': 1.618033988749895
        }

    @property
    def history(self) -> List[str]:
        """Returns the history of operations performed."""
        return self._history
    
    @property
    def memory(self) -> float:
        """Returns the current memory value."""
        return self._memory
    
    def clear_history(self) -> bool:
        """Clear the calculation history."""
        self._history.clear()
        return True
    
    def get_constant(self, name: str) -> Optional[float]:
        """Get a mathematical constant by name."""
        return self._constants.get(name.lower())


    # Mathematical operations
    def add(self, a: Union[int, float], b: Union[int, float]) -> float:
        result = a + b
        self._history.append(f"add({a}, {b}) = {result}")
        return result

    def subtract(self, a: Union[int, float], b: Union[int, float]) -> float:
        result = a - b
        self._history.append(f"subtract({a}, {b}) = {result}")
        return result

    def multiply(self, a: Union[int, float], b: Union[int, float]) -> float:
        result = a * b
        self._history.append(f"multiply({a}, {b}) = {result}")
        return result

    def divide(self, a: Union[int, float], b: Union[int, float]) -> float:
        if b == 0:
            raise ValueError("Cannot divide by zero.")
        result = a / b
        self._history.append(f"divide({a}, {b}) = {result}")
        return result
    
    def modulo(self, a: int, b: int) -> int:
        """Calculate modulo (remainder)."""
        if b == 0:
            raise ValueError("Cannot divide by zero.")
        result = a % b
        self._history.append(f"modulo({a}, {b}) = {result}")
        return result
    
    def absolute(self, a: Union[int, float]) -> float:
        """Return absolute value."""
        result = np.abs(a)
        self._history.append(f"absolute({a}) = {result}")
        return result
    
    def negate(self, a: Union[int, float]) -> float:
        """Negate a number."""
        result = -a
        self._history.append(f"negate({a}) = {result}")
        return result

    def sqrt(self, a: Union[int, float]) -> float:
        if a < 0:
            raise ValueError("Cannot take square root of negative number.")
        result = np.sqrt(a)
        self._history.append(f"sqrt({a}) = {result}")
        return result
    
    def cbrt(self, a: Union[int, float]) -> float:
        """Calculate cube root."""
        result = np.cbrt(a)
        self._history.append(f"cbrt({a}) = {result}")
        return result

    def power(self, a: Union[int, float], b: Union[int, float]) -> float:
        result = np.power(a, b)
        self._history.append(f"power({a}, {b}) = {result}")
        return result
    
    def exponential(self, x: Union[int, float]) -> float:
        """Calculate e^x."""
        result = np.exp(x)
        self._history.append(f"exp({x}) = {result}")
        return result
    
    def logarithm(self, x: Union[int, float], base: float = np.e) -> float:
        """Calculate logarithm with specified base."""
        if x <= 0:
            raise ValueError("Logarithm undefined for non-positive numbers.")
        if base == np.e:
            result = np.log(x)
        elif base == 10:
            result = np.log10(x)
        elif base == 2:
            result = np.log2(x)
        else:
            result = np.log(x) / np.log(base)
        self._history.append(f"log({x}, base={base}) = {result}")
        return result

    def factorial(self, a: int) -> int:
        if a < 0:
            raise ValueError("Cannot take factorial of negative number.")
        result = special.factorial(a)
        self._history.append(f"factorial({a}) = {result}")
        return result
    
    # Trigonometric operations
    def sine(self, angle: float, in_degrees: bool = False) -> float:
        """Calculate sine of angle."""
        if in_degrees:
            angle = np.deg2rad(angle)
        result = np.sin(angle)
        self._history.append(f"sin({angle_repr}) = {result}")
        return result
    
    def cosine(self, angle: float, in_degrees: bool = False) -> float:
        """Calculate cosine of angle."""
        if in_degrees:
            angle = np.deg2rad(angle)
        result = np.cos(angle)
        self._history.append(f"cos({angle_repr}) = {result}")
        return result
    
    def tangent(self, angle: float, in_degrees: bool = False) -> float:
        """Calculate tangent of angle."""
        if in_degrees:
            angle = np.deg2rad(angle)
        result = np.tan(angle)
        self._history.append(f"tan({angle_repr}) = {result}")
        return result
    
    # Statistical operations (Refactored with NumPy/SciPy)
    def mean(self, numbers: List[Union[int, float]]) -> float:
        """Calculate arithmetic mean."""
        if not numbers:
            raise ValueError("Cannot calculate mean of empty list.")
        result = np.mean(numbers)
        self._history.append(f"mean({numbers}) = {result}")
        return result
    
    def median(self, numbers: List[Union[int, float]]) -> float:
        """Calculate median value."""
        if not numbers:
            raise ValueError("Cannot calculate median of empty list.")
        result = np.median(numbers)
        self._history.append(f"median({numbers}) = {result}")
        return result
    
    def mode(self, numbers: List[Union[int, float]]) -> Union[int, float]:
        """Calculate mode (most frequent value)."""
        if not numbers:
            raise ValueError("Cannot calculate mode of empty list.")
        # stats.mode returns an object; .mode gets the value
        result = stats.mode(numbers, keepdims=False).mode
        self._history.append(f"mode({numbers}) = {result}")
        return result
    
    def range_calc(self, numbers: List[Union[int, float]]) -> float:
        """Calculate range (max - min)."""
        if not numbers:
            raise ValueError("Cannot calculate range of empty list.")
        result = np.ptp(numbers)  # ptp = "peak to peak"
        self._history.append(f"range({numbers}) = {result}")
        return result
    
    def variance(self, numbers: List[Union[int, float]]) -> float:
        """Calculate variance."""
        if len(numbers) < 2:
            raise ValueError("Need at least 2 numbers for variance.")
        result = np.var(numbers)
        self._history.append(f"variance({numbers}) = {result}")
        return result
    
    def standard_deviation(self, numbers: List[Union[int, float]]) -> float:
        """Calculate standard deviation."""
        if len(numbers) < 2:
            raise ValueError("Need at least 2 numbers for std dev.")
        result = np.std(numbers)
        self._history.append(f"std_dev({numbers}) = {result}")
        return result

    # --- Number theory (static) ---
    @staticmethod
    def is_even(n: int) -> bool:
        """Check if a number is even."""
        return n % 2 == 0

    @staticmethod
    def is_odd(n: int) -> bool:
        """Check if a number is odd."""
        return n % 2 != 0
    
    @staticmethod
    def is_prime(n: int) -> bool:
        """Check if a number is prime (using sympy)."""
        return sympy.isprime(n)
    
    @staticmethod
    def is_perfect_square(n: int) -> bool:
        """Check if a number is a perfect square."""
        if n < 0:
            return False
        root = int(np.sqrt(n))
        return root * root == n
    
    @staticmethod
    def gcd(a: int, b: int) -> int:
        """Calculate greatest common divisor."""
        return np.gcd(a, b)
    
    @staticmethod
    def lcm(a: int, b: int) -> int:
        """Calculate least common multiple."""
        return np.lcm(a, b)

    # --- String operations (no library changes needed) ---
    def reverse_string(self, s: str) -> str:
        result = s[::-1]
        self._history.append(f"reverse_string('{s}') = '{result}'")
        return result

    def capitalize_words(self, s: str) -> str:
        result = ' '.join(word.capitalize() for word in s.split())
        self._history.append(f"capitalize_words('{s}') = '{result}'")
        return result

    def count_vowels(self, s: str) -> int:
        vowels = 'aeiouAEIOU'
        result = sum(1 for char in s if char in vowels)
        self._history.append(f"count_vowels('{s}') = {result}")
        return result
    
    def count_consonants(self, s: str) -> int:
        """Count consonants in a string."""
        consonants = 'bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ'
        result = sum(1 for char in s if char in consonants)
        self._history.append(f"count_consonants('{s}') = {result}")
        return result
    
    def remove_whitespace(self, s: str) -> str:
        """Remove all whitespace from string."""
        result = ''.join(s.split())
        self._history.append(f"remove_whitespace('{s}') = '{result}'")
        return result
    
    def count_words(self, s: str) -> int:
        """Count words in a string."""
        result = len(s.split())
        self._history.append(f"count_words('{s}') = {result}")
        return result
    
    def reverse_words(self, s: str) -> str:
        """Reverse the order of words."""
        result = ' '.join(s.split()[::-1])
        self._history.append(f"reverse_words('{s}') = '{result}'")
        return result
    
    def is_anagram(self, s1: str, s2: str) -> bool:
        """Check if two strings are anagrams."""
        result = sorted(s1.lower().replace(' ', '')) == sorted(s2.lower().replace(' ', ''))
        self._history.append(f"is_anagram('{s1}', '{s2}') = {result}")
        return result
    
    def longest_word(self, s: str) -> str:
        """Find the longest word in a string."""
        words = s.split()
        if not words:
            return ""
        result = max(words, key=len)
        self._history.append(f"longest_word('{s}') = '{result}'")
        return result
    
    def extract_numbers(self, s: str) -> List[int]:
        """Extract all numbers from a string."""
        result = [int(num) for num in re.findall(r'-?\d+', s)]
        self._history.append(f"extract_numbers('{s}') = {result}")
        return result
    
    def validate_email(self, email: str) -> bool:
        """Validate email format."""
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        result = bool(re.match(pattern, email))
        self._history.append(f"validate_email('{email}') = {result}")
        return result

    # --- List operations (Refactored with NumPy) ---
    def flatten_list(self, nested_list: List[List[Union[int, float]]]) -> List[Union[int, float]]:
        """Flatten list using NumPy."""
        result = np.array(nested_list).ravel().tolist()
        self._history.append(f"flatten_list({nested_list}) = {result}")
        return result

    def unique_elements(self, lst: List[Union[int, float, str]]) -> List[Union[int, float, str]]:
        """Get unique elements using NumPy (Note: this will sort the list)."""
        result = np.unique(lst).tolist()
        self._history.append(f"unique_elements({lst}) = {result}")
        return result
    
    def sort_list(self, lst: List[Union[int, float]], reverse: bool = False) -> List[Union[int, float]]:
        """Sort a list of numbers (using built-in as it handles reverse nicely)."""
        result = sorted(lst, reverse=reverse)
        self._history.append(f"sort_list({lst}, reverse={reverse}) = {result}")
        return result
    
    def find_max(self, lst: List[Union[int, float]]) -> Union[int, float]:
        """Find maximum value in list."""
        if not lst:
            raise ValueError("Cannot find max of empty list.")
        result = np.max(lst)
        self._history.append(f"find_max({lst}) = {result}")
        return result
    
    def find_min(self, lst: List[Union[int, float]]) -> Union[int, float]:
        """Find minimum value in list."""
        if not lst:
            raise ValueError("Cannot find min of empty list.")
        result = np.min(lst)
        self._history.append(f"find_min({lst}) = {result}")
        return result
    
    def sum_list(self, lst: List[Union[int, float]]) -> Union[int, float]:
        """Calculate sum of list elements."""
        result = np.sum(lst)
        self._history.append(f"sum_list({lst}) = {result}")
        return result
    
    def product_list(self, lst: List[Union[int, float]]) -> Union[int, float]:
        """Calculate product of list elements."""
        if not lst:
            return 0
        result = np.prod(lst)
        self._history.append(f"product_list({lst}) = {result}")
        return result
    
    def remove_duplicates(self, lst: List[Any]) -> List[Any]:
        """Remove duplicates while preserving order (built-in logic is best)."""
        seen = set()
        result = []
        for item in lst:
            if item not in seen:
                seen.add(item)
                result.append(item)
        self._history.append(f"remove_duplicates({lst}) = {result}")
        return result
    
    def list_intersection(self, lst1: List[Any], lst2: List[Any]) -> List[Any]:
        """Find common elements between two lists."""
        result = np.intersect1d(lst1, lst2).tolist()
        self._history.append(f"intersection({lst1}, {lst2}) = {result}")
        return result
    
    def list_union(self, lst1: List[Any], lst2: List[Any]) -> List[Any]:
        """Find union of two lists."""
        result = np.union1d(lst1, lst2).tolist()
        self._history.append(f"union({lst1}, {lst2}) = {result}")
        return result

    # --- Utility operations ---
    def is_palindrome(self, s: str) -> bool:
        result = s == s[::-1]
        self._history.append(f"is_palindrome('{s}') = {result}")
        return result

    def word_count(self, s: str) -> int:
        result = len(s.split())
        self._history.append(f"word_count('{s}') = {result}")
        return result
    
    def char_frequency(self, s: str) -> Dict[str, int]:
        """Count frequency of each character."""
        result = dict(Counter(s))
        self._history.append(f"char_frequency('{s}') = {result}")
        return result
    
    def fibonacci(self, n: int) -> int:
        """Calculate nth Fibonacci number."""
        if n < 0:
            raise ValueError("Fibonacci not defined for negative numbers.")
        if n <= 1:
            return n
        a, b = 0, 1
        for _ in range(2, n + 1):
            a, b = b, a + b
        self._history.append(f"fibonacci({n}) = {b}")
        return b
    
    def fibonacci_sequence(self, n: int) -> List[int]:
        """Generate Fibonacci sequence up to n terms."""
        if n <= 0:
            return []
        if n == 1:
            return [0]
        seq = [0, 1]
        for i in range(2, n):
            seq.append(seq[i-1] + seq[i-2])
        self._history.append(f"fibonacci_sequence({n}) = {seq}")
        return seq
    
    def convert_temperature(self, temp: float, from_unit: str, to_unit: str) -> float:
        """Convert temperature between Celsius, Fahrenheit, and Kelvin."""
        from_unit = from_unit.upper()[0]  # C, F, or K
        to_unit = to_unit.upper()[0]
        
        # Convert to Celsius first
        if from_unit == 'F':
            celsius = (temp - 32) * 5/9
        elif from_unit == 'K':
            celsius = temp - 273.15
        else:
            celsius = temp
        
        # Convert from Celsius to target
        if to_unit == 'F':
            result = celsius * 9/5 + 32
        elif to_unit == 'K':
            result = celsius + 273.15
        else:
            result = celsius
        
        self._history.append(f"convert_temp({temp}°{from_unit} to °{to_unit}) = {result}")
        return result
    
    def calculate_percentage(self, part: float, whole: float) -> float:
        """Calculate what percentage 'part' is of 'whole'."""
        if whole == 0:
            raise ValueError("Cannot calculate percentage of zero.")
        result = (part / whole) * 100
        self._history.append(f"percentage({part} of {whole}) = {result}%")
        return result
    
    def calculate_discount(self, original_price: float, discount_percent: float) -> float:
        """Calculate final price after discount."""
        if discount_percent < 0 or discount_percent > 100:
            raise ValueError("Discount must be between 0 and 100.")
        result = original_price * (1 - discount_percent / 100)
        self._history.append(f"discount({original_price}, {discount_percent}%) = {result}")
        return result
    
    def compound_interest(self, principal: float, rate: float, time: float, n: int = 1) -> float:
        """Calculate compound interest. n = compounding frequency per year."""
        result = principal * (1 + rate / (100 * n)) ** (n * time)
        self._history.append(f"compound_interest(P={principal}, r={rate}%, t={time}, n={n}) = {result}")
        return result
    
    def quadratic_roots(self, a: float, b: float, c: float) -> Tuple[Optional[float], Optional[float]]:
        """Calculate roots of quadratic equation ax² + bx + c = 0."""
        if a == 0:
            raise ValueError("Coefficient 'a' cannot be zero in quadratic equation.")
        
        # Use NumPy's robust root finder
        roots = np.roots([a, b, c])
        
        # Match original function behavior: return (None, None) for complex roots
        if np.iscomplexobj(roots):
            self._history.append(f"quadratic_roots({a}x² + {b}x + {c}) = (Complex Roots)")
            return (None, None)
        else:
            result = (roots[0], roots[1])
            self._history.append(f"quadratic_roots({a}x² + {b}x + {c}) = {result}")
            return result
    
    # --- Memory operations ---
    def memory_add(self, value: float) -> float:
        """Add value to memory."""
        self._memory += value
        self._history.append(f"M+ {value} = {self._memory}")
        return self._memory
    
    def memory_subtract(self, value: float) -> float:
        """Subtract value from memory."""
        self._memory -= value
        self._history.append(f"M- {value} = {self._memory}")
        return self._memory
    
    def memory_recall(self) -> float:
        """Recall memory value."""
        return self._memory
    
    def memory_clear(self) -> float:
        """Clear memory."""
        self._memory = 0.0
        self._history.append("MC (memory cleared)")
        return self._memory

# ==================================================
# === STANDALONE FUNCTIONS (Refactored) ===
# ==================================================

def greet(name: str, excited: bool = False) -> str:
    """Return a greeting message."""
    msg = f"Hello, {name}!"
    if excited:
        msg += " Welcome!"
    return msg

def is_leap_year(year: int) -> bool:
    """Check if a year is a leap year."""
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)

def days_in_month(month: int, year: int) -> int:
    """Get number of days in a month."""
    if month < 1 or month > 12:
        raise ValueError("Month must be between 1 and 12.")
    
    days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    
    if month == 2 and is_leap_year(year):
        return 29
    return days[month - 1]

def binary_to_decimal(binary: str) -> int:
    """Convert binary string to decimal."""
    return int(binary, 2)

def decimal_to_binary(decimal: int) -> str:
    """Convert decimal to binary string."""
    return bin(decimal)[2:]

def hex_to_decimal(hex_str: str) -> int:
    """Convert hexadecimal string to decimal."""
    return int(hex_str, 16)

def decimal_to_hex(decimal: int) -> str:
    """Convert decimal to hexadecimal string."""
    return hex(decimal)[2:]

def generate_random_number(min_val: int, max_val: int) -> int:
    """Generate a random number between min and max."""
    return np.random.randint(min_val, max_val + 1)

def calculate_bmi(weight: float, height: float) -> float:
    """Calculate Body Mass Index (BMI). Weight in kg, height in meters."""
    if height <= 0:
        raise ValueError("Height must be positive.")
    return weight / (height ** 2)

def classify_bmi(bmi: float) -> str:
    """Classify BMI into categories."""
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal weight"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"

# --- Matrix Operations (Refactored with NumPy) ---
def matrix_multiply(matrix_a: List[List[float]], matrix_b: List[List[float]]) -> List[List[float]]:
    """Multiply two matrices using NumPy."""
    try:
        # Use @ operator for matrix multiplication
        result = (np.array(matrix_a) @ np.array(matrix_b)).tolist()
        return result
    except ValueError as e:
        raise ValueError(f"Matrix multiplication error: {e}")

def matrix_transpose(matrix: List[List[float]]) -> List[List[float]]:
    """Transpose a matrix using NumPy."""
    if not matrix:
        return []
    return np.array(matrix).T.tolist()

def determinant_2x2(matrix: List[List[float]]) -> float:
    """Calculate determinant of 2x2 matrix (or any NxN matrix) using NumPy."""
    if len(matrix) != 2 or len(matrix[0]) != 2:
        raise ValueError("Matrix must be 2x2.")
    # np.linalg.det is more general and robust
    return np.linalg.det(matrix)

# --- Sorting & Searching (Refactored with NumPy) ---
def bubble_sort(arr: List[int]) -> List[int]:
    """Sort array using NumPy (much faster than bubble sort)."""
    # 'stable' sort preserves order of equal elements, similar to bubble sort
    return np.sort(arr, kind='stable').tolist()

def binary_search(arr: List[int], target: int) -> int:
    """Perform binary search using NumPy. Assumes arr is sorted."""
    index = np.searchsorted(arr, target)
    if index < len(arr) and arr[index] == target:
        return index
    return -1

def quick_sort(arr: List[int]) -> List[int]:
    """Sort array using NumPy's quicksort implementation."""
    return np.sort(arr, kind='quicksort').tolist()

def merge_sort(arr: List[int]) -> List[int]:
    """Sort array using NumPy's mergesort implementation."""
    return np.sort(arr, kind='mergesort').tolist()

def merge(left: List[int], right: List[int]) -> List[int]:
    """Merge two sorted arrays. (Not needed if using np.sort)"""
    # This function is typically a helper for merge_sort.
    # Since merge_sort is replaced, this isn't strictly necessary
    # but we'll leave it in case it's called directly.
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result

# --- Number Theory (Refactored) ---
def find_prime_factors(n: int) -> List[int]:
    """Find all prime factors of a number using SymPy."""
    if n <= 1:
        return []
    # sympy.primefactors returns a list of prime factors
    return sympy.primefactors(n)

def is_perfect_number(n: int) -> bool:
    """Check if a number is perfect (equals sum of its proper divisors)."""
    if n <= 1:
        return False
    # Use sympy to get divisors, sum them, and subtract n
    divisor_sum = sum(sympy.divisors(n, proper=True))
    return divisor_sum == n

def collatz_sequence(n: int) -> List[int]:
    """Generate Collatz sequence (3n+1 problem)."""
    if n <= 0:
        raise ValueError("Number must be positive.")
    sequence = [n]
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        sequence.append(n)
    return sequence

# --- Combinatorics (Refactored with SciPy) ---
def calculate_permutations(n: int, r: int) -> int:
    """Calculate permutations: P(n,r) = n!/(n-r)!"""
    return special.perm(n, r, exact=True)

def calculate_combinations(n: int, r: int) -> int:
    """Calculate combinations: C(n,r) = n!/(r!(n-r)!)"""
    return special.comb(n, r, exact=True)

# --- String Distance ---
def hamming_distance(str1: str, str2: str) -> int:
    """Calculate Hamming distance between two strings."""
    if len(str1) != len(str2):
        raise ValueError("Strings must be of equal length.")
    return sum(c1 != c2 for c1, c2 in zip(str1, str2))

def levenshtein_distance(str1: str, str2: str) -> int:
    """Calculate Levenshtein (edit) distance between two strings."""
    m, n = len(str1), len(str2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if str1[i-1] == str2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    return dp[m][n]

# --- Advanced Math (Refactored) ---
def nth_root(number: float, n: int) -> float:
    """Calculate nth root of a number."""
    if n == 0:
        raise ValueError("Root degree cannot be zero.")
    if n % 2 == 0 and number < 0:
        raise ValueError("Cannot calculate even root of negative number.")
    return np.power(number, 1/n)

def geometric_mean(numbers: List[float]) -> float:
    """Calculate geometric mean using SciPy."""
    if not numbers:
        raise ValueError("Cannot calculate geometric mean of empty list.")
    return stats.gmean(numbers)

def harmonic_mean(numbers: List[float]) -> float:
    """Calculate harmonic mean using SciPy."""
    if not numbers:
        raise ValueError("Cannot calculate harmonic mean of empty list.")
    return stats.hmean(numbers)

# --- Geometry & Distance (Refactored) ---
def euclidean_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
    """Calculate Euclidean distance between two 2D points using SciPy."""
    return spatial.distance.euclidean(point1, point2)

def manhattan_distance(point1: Tuple[int, int], point2: Tuple[int, int]) -> int:
    """Calculate Manhattan distance between two 2D points using SciPy."""
    # Note: spatial.distance.cityblock returns float, so we cast to int
    return int(spatial.distance.cityblock(point1, point2))

def calculate_slope(point1: Tuple[float, float], point2: Tuple[float, float]) -> Optional[float]:
    """Calculate slope between two points. Returns None for vertical line."""
    if point2[0] == point1[0]:
        return None
    return (point2[1] - point1[1]) / (point2[0] - point1[0])

def midpoint(point1: Tuple[float, float], point2: Tuple[float, float]) -> Tuple[float, float]:
    """Calculate midpoint between two 2D points."""
    return ((point1[0] + point2[0]) / 2, (point1[1] + point2[1]) / 2)

def circle_area(radius: float) -> float:
    """Calculate area of a circle."""
    if radius < 0:
        raise ValueError("Radius cannot be negative.")
    return np.pi * radius ** 2

def circle_circumference(radius: float) -> float:
    """Calculate circumference of a circle."""
    if radius < 0:
        raise ValueError("Radius cannot be negative.")
    return 2 * np.pi * radius

def triangle_area(base: float, height: float) -> float:
    """Calculate area of a triangle."""
    if base < 0 or height < 0:
        raise ValueError("Dimensions cannot be negative.")
    return 0.5 * base * height

def rectangle_area(length: float, width: float) -> float:
    """Calculate area of a rectangle."""
    if length < 0 or width < 0:
        raise ValueError("Dimensions cannot be negative.")
    return length * width

def sphere_volume(radius: float) -> float:
    """Calculate volume of a sphere."""
    if radius < 0:
        raise ValueError("Radius cannot be negative.")
    return (4/3) * np.pi * radius ** 3

def cylinder_volume(radius: float, height: float) -> float:
    """Calculate volume of a cylinder."""
    if radius < 0 or height < 0:
        raise ValueError("Dimensions cannot be negative.")
    return np.pi * radius ** 2 * height

def cone_volume(radius: float, height: float) -> float:
    """Calculate volume of a cone."""
    if radius < 0 or height < 0:
        raise ValueError("Dimensions cannot be negative.")
    return (1/3) * np.pi * radius ** 2 * height

def pythagorean_theorem(a: float, b: float) -> float:
    """Calculate hypotenuse using Pythagorean theorem (np.hypot is robust)."""
    if a < 0 or b < 0:
        raise ValueError("Sides cannot be negative.")
    return np.hypot(a, b)

def is_pythagorean_triple(a: int, b: int, c: int) -> bool:
    """Check if three numbers form a Pythagorean triple."""
    sides = sorted([a, b, c])
    return sides[0]**2 + sides[1]**2 == sides[2]**2

# --- Number Manipulation ---
def sum_of_digits(n: int) -> int:
    """Calculate sum of digits in a number."""
    return sum(int(digit) for digit in str(abs(n)))

def reverse_number(n: int) -> int:
    """Reverse the digits of a number."""
    sign = -1 if n < 0 else 1
    return sign * int(str(abs(n))[::-1])

def is_armstrong_number(n: int) -> bool:
    """Check if a number is an Armstrong number."""
    if n < 0:
        return False
    digits = [int(d) for d in str(n)]
    power = len(digits)
    return sum(d ** power for d in digits) == n

def digital_root(n: int) -> int:
    """Calculate digital root (recursive sum of digits until single digit)."""
    n = abs(n)
    while n >= 10:
        n = sum(int(digit) for digit in str(n))
    return n

def is_happy_number(n: int) -> bool:
    """Check if a number is a happy number."""
    seen = set()
    while n != 1 and n not in seen:
        seen.add(n)
        n = sum(int(digit) ** 2 for digit in str(n))
    return n == 1

# --- Simple Converters & Finance ---
def calculate_age(birth_year: int, current_year: int = 2025) -> int:
    """Calculate age given birth year."""
    if birth_year > current_year:
        raise ValueError("Birth year cannot be in the future.")
    return current_year - birth_year

def celsius_to_fahrenheit(celsius: float) -> float:
    """Convert Celsius to Fahrenheit."""
    return celsius * 9/5 + 32

def fahrenheit_to_celsius(fahrenheit: float) -> float:
    """Convert Fahrenheit to Celsius."""
    return (fahrenheit - 32) * 5/9

def kilometers_to_miles(km: float) -> float:
    """Convert kilometers to miles."""
    return km * 0.621371

def miles_to_kilometers(miles: float) -> float:
    """Convert miles to kilometers."""
    return miles * 1.60934

def calculate_loan_payment(principal: float, annual_rate: float, years: int) -> float:
    """Calculate monthly loan payment (NumPy's pmt function is ideal)."""
    if principal <= 0 or annual_rate < 0 or years <= 0:
        raise ValueError("Invalid loan parameters.")
    
    monthly_rate = annual_rate / 100 / 12
    num_payments = years * 12
    
    if monthly_rate == 0:
        return principal / num_payments
    
    # np.pmt(rate, nper, pv)
    # Note: np.pmt returns a negative value (payment), so we make it positive
    return -np.pmt(monthly_rate, num_payments, principal)

def calculate_tip(bill_amount: float, tip_percent: float) -> float:
    """Calculate tip amount."""
    if bill_amount < 0 or tip_percent < 0:
        raise ValueError("Amounts cannot be negative.")
    return bill_amount * tip_percent / 100

def split_bill(total_amount: float, num_people: int, tip_percent: float = 0) -> float:
    """Calculate amount per person including tip."""
    if num_people <= 0:
        raise ValueError("Number of people must be positive.")
    
    tip = calculate_tip(total_amount, tip_percent)
    return (total_amount + tip) / num_people

# Example usage
if __name__ == "__main__":
    calc = Calculator()
    print("Add:", calc.add(2, 3))
    print("Subtract:", calc.subtract(5, 2))
    print("Multiply:", calc.multiply(3, 4))
    print("Divide:", calc.divide(10, 2))
    print("Sqrt:", calc.sqrt(16))
    print("Power:", calc.power(2, 5))
    print("Factorial:", calc.factorial(5))
    print("Mean:", calc.mean([1, 2, 3, 4, 5]))
    print("Is Prime:", calc.is_prime(17))
    print("Fibonacci:", calc.fibonacci(10))
    print("Matrix Multiply:", matrix_multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]]))
    print("Quick Sort:", quick_sort([3, 1, 4, 1, 5, 9, 2, 6]))
    print("Binary Search:", binary_search([1, 2, 3, 4, 5, 6, 9], 3)) # Requires sorted list
    print("Prime Factors:", find_prime_factors(60))
    print("Collatz Sequence:", collatz_sequence(10))
    print("History:", calc.history)
    print(greet("Raj", excited=True))