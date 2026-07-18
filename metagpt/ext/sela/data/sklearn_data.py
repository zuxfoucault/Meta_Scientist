# from sklearn.datasets import load_digits
# # X_digits, y_digits = load_digits(return_X_y=True, data_home="/home/j/johngrif/foucault/project/dataset")
# X_digits, y_digits = load_digits(return_X_y=True)
import os
from sklearn.datasets import get_data_home
data_home_path = get_data_home()
os.path.exists(data_home_path)
__import__("IPython").embed()
q = __import__("functools").partial(__import__("os")._exit, 0); q()
