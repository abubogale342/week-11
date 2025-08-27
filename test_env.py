import sys
import numpy as np
import pandas as pd
import pmdarima
import matplotlib
import seaborn as sns
import yfinance as yf

print("Python version:", sys.version)
print("NumPy version:", np.__version__)
print("pandas version:", pd.__version__)
print("pmdarima version:", pmdarima.__version__)
print("matplotlib version:", matplotlib.__version__)
print("seaborn version:", sns.__version__)
print("yfinance version:", yf.__version__)

# Test basic functionality
try:
    print("\nTesting NumPy and pandas...")
    df = pd.DataFrame({'A': np.random.rand(5), 'B': np.random.rand(5)})
    print("Random DataFrame:")
    print(df)
    print("\nEnvironment is working correctly!")
except Exception as e:
    print(f"Error: {str(e)}")
