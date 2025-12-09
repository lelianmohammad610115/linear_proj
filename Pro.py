import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import sympy as sp
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


def parse_matrix(text):
    """
    Convert a text block into a NumPy matrix.
    Each line = one row. Elements separated by spaces or commas.
    Example:
        1 2 3
        4 5 6
    or:
        1, 2, 3
        4, 5, 6
    """
    try:
        rows = []
        for line in text.strip().replace(";", "\n").splitlines():
            if not line.strip():
                continue
            parts = line.replace(",", " ").split()
            row = [float(x) for x in parts]
            rows.append(row)
        if not rows:
            raise ValueError("Empty matrix.")
        n_cols = len(rows[0])
        for r in rows:
            if len(r) != n_cols:
                raise ValueError("Rows have different lengths.")
        return np.array(rows, dtype=float)
    except Exception as e:
        raise ValueError(f"Error parsing matrix: {e}")

def matrix_to_str(A):
    """Format a NumPy matrix as a readable string."""
    return "\n".join(" ".join(f"{val:.4g}" for val in row) for row in A)

def ref(A):
    """Compute Row Echelon Form (REF) of A (Gaussian elimination)."""
    A = A.astype(float).copy()
    m, n = A.shape
    row = 0
    for col in range(n):
        pivot = None
        for r in range(row, m):
            if abs(A[r, col]) > 1e-12:
                pivot = r
                break
        if pivot is None:
            continue
        if pivot != row:
            A[[row, pivot]] = A[[pivot, row]]
        for r in range(row + 1, m):
            if abs(A[r, col]) > 1e-12:
                factor = A[r, col] / A[row, col]
                A[r, col:] -= factor * A[row, col:]
        row += 1
        if row == m:
            break
    return A

def rref(A):
    """Compute Reduced Row Echelon Form (RREF) of A (Gauss-Jordan)."""
    A = A.astype(float).copy()
    m, n = A.shape
    row = 0
    for col in range(n):
        pivot = None
        for r in range(row, m):
            if abs(A[r, col]) > 1e-12:
                pivot = r
                break
        if pivot is None:
            continue
        if pivot != row:
            A[[row, pivot]] = A[[pivot, row]]
        pivot_val = A[row, col]
        A[row, :] = A[row, :] / pivot_val
        for r in range(m):
            if r != row and abs(A[r, col]) > 1e-12:
                factor = A[r, col]
                A[r, :] -= factor * A[row, :]
        row += 1
        if row == m:
            break
    A[abs(A) < 1e-12] = 0.0
    return A

def determinant(A):
    """Determinant of A."""
    return float(np.linalg.det(A))

def cramer(A, b):
    """
    Solve A x = b using Cramer's rule.
    A must be n×n and b must be n×1 (or n elements).
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).reshape(-1, 1)
    n, m = A.shape
    if n != m:
        raise ValueError("Cramer's rule requires a square matrix A (n×n).")
    if b.shape[0] != n:
        raise ValueError("Vector b must have n entries.")
    detA = np.linalg.det(A)
    if abs(detA) < 1e-12:
        raise ValueError("det(A) = 0 → the system cannot be solved by Cramer's rule.")
    x = np.zeros((n, 1))
    for j in range(n):
        Aj = A.copy()
        Aj[:, j] = b[:, 0]
        x[j, 0] = np.linalg.det(Aj) / detA
    return x, detA

def rank(A):
    """Rank of A."""
    return np.linalg.matrix_rank(A)

def linear_independence(A):
    """
    Check linear independence of the columns of A.
    If rank(A) = number of columns, they are linearly independent.
    """
    A = np.array(A, dtype=float)
    n = A.shape[1]
    r = rank(A)
    return r == n, r

def basis_row_space(A):
    """Basis for the row space using nonzero rows of RREF(A)."""
    R = rref(A)
    basis = []
    for row in R:
        if np.any(abs(row) > 1e-12):
            basis.append(row)
    return np.array(basis)

def basis_col_space(A):
    """
    Basis for the column space of A: the pivot columns in A,
    determined using RREF(A).
    """
    A = np.array(A, dtype=float)
    R = rref(A)
    m, n = A.shape
    pivot_cols = []
    pivot_row = 0
    for col in range(n):
        column = R[:, col]
        ones = np.where(abs(column - 1) < 1e-12)[0]
        if len(ones) == 1:
            r = ones[0]
            if r >= pivot_row:
                pivot_cols.append(col)
                pivot_row = r + 1
    basis = A[:, pivot_cols]
    return basis, pivot_cols

def eigen_data(A):
    """Eigenvalues and eigenvectors of A."""
    vals, vecs = np.linalg.eig(A)
    return vals, vecs

def diagonalization(A):
    """
    Check if A is diagonalizable.
    If yes, return (True, P, D, P*D*P^-1) such that A ≈ P D P^{-1}.
    Otherwise return (False, None, None, None).
    """
    A = np.array(A, dtype=float)
    n, m = A.shape
    if n != m:
        raise ValueError("Diagonalization requires a square matrix.")
    vals, vecs = np.linalg.eig(A)
    P = vecs
    r = np.linalg.matrix_rank(P)
    if r == n:
        P_inv = np.linalg.inv(P)
        D = P_inv @ A @ P
        verification = P @ D @ P_inv
        return True, P, D, verification
    else:
        return False, None, None, None



class LinearAlgebraFrame(ttk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent)
        self.controller = controller

        self['padding'] = (10, 10, 10, 10)

        header = ttk.Frame(self)
        header.pack(fill=tk.X, pady=(0, 10))

        title_label = ttk.Label(
            header,
            text="Part A – Linear Algebra Toolkit",
            style="Header.TLabel"
        )
        title_label.pack(side=tk.LEFT)

        back_btn = ttk.Button(
            header,
            text="⟵ Back to Home",
            style="Primary.TButton",
            command=lambda: self.controller.show_frame("HomeFrame")
        )
        back_btn.pack(side=tk.RIGHT)

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_ops = ttk.Frame(notebook)
        self.tab_examples = ttk.Frame(notebook)

        notebook.add(self.tab_ops, text="Operations")
        notebook.add(self.tab_examples, text="Examples")

        self.build_operations_tab()
        self.build_examples_tab()

    def build_operations_tab(self):
        tab = self.tab_ops

        main_frame = ttk.Frame(tab)
        main_frame.pack(fill=tk.BOTH, expand=True)

        input_frame = ttk.LabelFrame(main_frame, text="Input Matrices / Vectors")
        input_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        output_frame = ttk.LabelFrame(main_frame, text="Result")
        output_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))

        ttk.Label(input_frame, text="Matrix A:", style="SubHeader.TLabel").pack(anchor=tk.W)
        self.text_A = tk.Text(
            input_frame, 
            width=40, 
            height=10, 
            font=("Consolas", 10),
            bg="#101820",
            fg="#FFFFFF"
        )
        self.text_A.pack(fill=tk.BOTH, expand=True, pady=5)

        ttk.Label(input_frame, text="Matrix / Vector B or b (optional):", style="SubHeader.TLabel").pack(anchor=tk.W)
        self.text_B = tk.Text(
            input_frame, 
            width=40, 
            height=5, 
            font=("Consolas", 10),
            bg="#101820",
            fg="#FFFFFF"
        )
        self.text_B.pack(fill=tk.BOTH, expand=True, pady=5)

        self.ops = [
            "Row Echelon Form (REF)",
            "Reduced Row Echelon Form (RREF)",
            "Matrix Addition A + B",
            "Matrix Subtraction A - B",
            "Scalar Multiply (k * A)",
            "Matrix Multiplication A * B",
            "Determinant det(A)",
            "Cramer's Rule (A x = b)",
            "Linear Independence (columns of A)",
            "Basis & Dimension (span of columns of A)",
            "Eigenvalues & Eigenvectors of A",
            "Diagonalization of A"
        ]
        ttk.Label(input_frame, text="Select operation:", style="SubHeader.TLabel").pack(anchor=tk.W, pady=(10, 0))
        self.operation_var = tk.StringVar(value=self.ops[0])
        self.combo_ops = ttk.Combobox(
            input_frame, values=self.ops, textvariable=self.operation_var, state="readonly"
        )
        self.combo_ops.pack(fill=tk.X, pady=5)

        scalar_frame = ttk.Frame(input_frame)
        scalar_frame.pack(fill=tk.X, pady=5)
        ttk.Label(scalar_frame, text="Scalar k (for k * A):").pack(side=tk.LEFT)
        self.scalar_entry = ttk.Entry(scalar_frame, width=10)
        self.scalar_entry.pack(side=tk.LEFT, padx=5)
        self.scalar_entry.insert(0, "2")

        self.btn_compute = ttk.Button(
            input_frame, text="Compute", style="Accent.TButton", command=self.compute
        )
        self.btn_compute.pack(fill=tk.X, pady=10)

        self.text_output = tk.Text(
            output_frame, 
            width=60, 
            height=25, 
            font=("Consolas", 10),
            bg="#101820",
            fg="#FFFFFF"
        )
        self.text_output.pack(fill=tk.BOTH, expand=True)

    def build_examples_tab(self):
        tab = self.tab_examples

        ttk.Label(
            tab,
            text="Examples – click any example to auto-fill and compute:",
            style="SubHeader.TLabel"
        ).pack(anchor=tk.W, pady=(0, 10), padx=5)

        btn_frame = ttk.Frame(tab)
        btn_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        examples = [
            ("REF Example", self.example_ref),
            ("RREF Example", self.example_rref),
            ("Addition A + B Example", self.example_add),
            ("Subtraction A - B Example", self.example_sub),
            ("Determinant Example", self.example_det),
            ("Eigenvalues & Eigenvectors Example", self.example_eig),
            ("Diagonalization Example", self.example_diag),
            ("Cramer's Rule Example", self.example_cramer),
            ("Matrix Multiplication Example", self.example_mul),
        ]

        for text, cmd in examples:
            ttk.Button(
                btn_frame, text=text, style="Primary.TButton",
                command=cmd
            ).pack(fill=tk.X, pady=4)


    def _set_matrices(self, A_str, B_str=None):
        self.text_A.delete("1.0", tk.END)
        self.text_A.insert(tk.END, A_str)
        self.text_B.delete("1.0", tk.END)
        if B_str is not None:
            self.text_B.insert(tk.END, B_str)

    def example_ref(self):
        self._set_matrices("1 2 3\n4 5 6")
        self.operation_var.set("Row Echelon Form (REF)")
        self.compute()

    def example_rref(self):
        self._set_matrices("1 2 3\n4 5 6")
        self.operation_var.set("Reduced Row Echelon Form (RREF)")
        self.compute()

    def example_add(self):
        self._set_matrices("1 2\n3 4", "5 6\n7 8")
        self.operation_var.set("Matrix Addition A + B")
        self.compute()

    def example_sub(self):
        self._set_matrices("5 6\n7 8", "1 2\n3 4")
        self.operation_var.set("Matrix Subtraction A - B")
        self.compute()

    def example_det(self):
        self._set_matrices("2 1\n3 4")
        self.operation_var.set("Determinant det(A)")
        self.compute()

    def example_eig(self):
        self._set_matrices("2 0\n0 3")
        self.operation_var.set("Eigenvalues & Eigenvectors of A")
        self.compute()

    def example_diag(self):
        self._set_matrices("4 1\n0 4")
        self.operation_var.set("Diagonalization of A")
        self.compute()

    def example_cramer(self):
        self._set_matrices("2 1\n1 1", "5\n3")
        self.operation_var.set("Cramer's Rule (A x = b)")
        self.compute()

    def example_mul(self):
        self._set_matrices("1 2\n3 4", "2 0\n1 2")
        self.operation_var.set("Matrix Multiplication A * B")
        self.compute()


    def compute(self):
        op = self.operation_var.get()
        self.text_output.delete("1.0", tk.END)

        try:
            A = parse_matrix(self.text_A.get("1.0", tk.END))
        except ValueError as e:
            messagebox.showerror("Error", str(e))
            return

        B_text = self.text_B.get("1.0", tk.END).strip()
        B = None
        if B_text:
            try:
                B = parse_matrix(B_text)
            except ValueError as e:
                messagebox.showerror("Error", f"Error parsing B/b: {e}")
                return

        try:
            if op == "Row Echelon Form (REF)":
                R = ref(A)
                self.text_output.insert(tk.END, "REF(A):\n")
                self.text_output.insert(tk.END, matrix_to_str(R))

            elif op == "Reduced Row Echelon Form (RREF)":
                R = rref(A)
                self.text_output.insert(tk.END, "RREF(A):\n")
                self.text_output.insert(tk.END, matrix_to_str(R))

            elif op == "Matrix Addition A + B":
                if B is None:
                    raise ValueError("Matrix B is required for A + B.")
                C = A + B
                self.text_output.insert(tk.END, "A + B:\n")
                self.text_output.insert(tk.END, matrix_to_str(C))

            elif op == "Matrix Subtraction A - B":
                if B is None:
                    raise ValueError("Matrix B is required for A - B.")
                C = A - B
                self.text_output.insert(tk.END, "A - B:\n")
                self.text_output.insert(tk.END, matrix_to_str(C))

            elif op == "Scalar Multiply (k * A)":
                try:
                    k = float(self.scalar_entry.get())
                except ValueError:
                    raise ValueError("Scalar k must be a number.")
                C = k * A
                self.text_output.insert(tk.END, f"{k} * A:\n")
                self.text_output.insert(tk.END, matrix_to_str(C))

            elif op == "Matrix Multiplication A * B":
                if B is None:
                    raise ValueError("Matrix B is required for A * B.")
                C = A @ B
                self.text_output.insert(tk.END, "A * B:\n")
                self.text_output.insert(tk.END, matrix_to_str(C))

            elif op == "Determinant det(A)":
                detA = determinant(A)
                self.text_output.insert(tk.END, f"det(A) = {detA:.6g}")

            elif op == "Cramer's Rule (A x = b)":
                if B is None:
                    raise ValueError("Vector b is required in the B/b field.")
                x, detA = cramer(A, B)
                self.text_output.insert(tk.END, f"det(A) = {detA:.6g}\n")
                self.text_output.insert(tk.END, "Solution x (by Cramer's rule):\n")
                self.text_output.insert(tk.END, matrix_to_str(x))

            elif op == "Linear Independence (columns of A)":
                independent, r = linear_independence(A)
                self.text_output.insert(tk.END, f"rank(A) = {r}\n")
                n = A.shape[1]
                if independent:
                    self.text_output.insert(
                        tk.END, f"The {n} column vectors are linearly independent."
                    )
                else:
                    self.text_output.insert(
                        tk.END, f"The {n} column vectors are NOT linearly independent."
                    )

            elif op == "Basis & Dimension (span of columns of A)":
                r = rank(A)
                col_basis, pivots = basis_col_space(A)
                row_basis = basis_row_space(A)
                self.text_output.insert(tk.END, f"dim(span(columns of A)) = rank(A) = {r}\n\n")
                self.text_output.insert(tk.END, "Basis for the Column Space (pivot columns of A):\n")
                self.text_output.insert(tk.END, matrix_to_str(col_basis) + "\n")
                self.text_output.insert(
                    tk.END, f"\nPivot column indices (0-based): {pivots}\n\n"
                )
                self.text_output.insert(tk.END, "Basis for the Row Space (from RREF(A)):\n")
                self.text_output.insert(tk.END, matrix_to_str(row_basis))

            elif op == "Eigenvalues & Eigenvectors of A":
                vals, vecs = eigen_data(A)
                self.text_output.insert(tk.END, "Eigenvalues:\n")
                self.text_output.insert(
                    tk.END, ", ".join(f"{v:.4g}" for v in vals) + "\n\n"
                )
                self.text_output.insert(
                    tk.END, "Eigenvectors (as columns of the matrix below):\n"
                )
                self.text_output.insert(tk.END, matrix_to_str(vecs))

            elif op == "Diagonalization of A":
                diag, P, D, verification = diagonalization(A)
                if not diag:
                    self.text_output.insert(
                        tk.END,
                        "A is not diagonalizable over the given field (based on eigen decomposition).",
                    )
                else:
                    self.text_output.insert(
                        tk.END, "A is diagonalizable: there exist P and D such that A = P D P^{-1}\n\n"
                    )
                    self.text_output.insert(tk.END, "P (matrix of eigenvectors):\n")
                    self.text_output.insert(tk.END, matrix_to_str(P) + "\n\n")
                    self.text_output.insert(tk.END, "D (diagonal matrix of eigenvalues):\n")
                    self.text_output.insert(tk.END, matrix_to_str(D) + "\n\n")
                    self.text_output.insert(tk.END, "Verification (P * D * P^-1):\n")
                    self.text_output.insert(tk.END, matrix_to_str(verification))

        except Exception as e:
            messagebox.showerror("Computation Error", str(e))



class ODESolverFrame(ttk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent)
        self.controller = controller

        self.x = sp.symbols('x')
        self.y_func = sp.Function('y')

        self['padding'] = (10, 10, 10, 10)

        header = ttk.Frame(self)
        header.pack(fill=tk.X, pady=(0, 10))

        title_label = ttk.Label(
            header,
            text="Part B – Differential Equations Solver",
            style="Header.TLabel"
        )
        title_label.pack(side=tk.LEFT)

        back_btn = ttk.Button(
            header,
            text="⟶ Back to Home",
            style="Primary.TButton",
            command=lambda: self.controller.show_frame("HomeFrame")
        )
        back_btn.pack(side=tk.RIGHT)

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_solver = ttk.Frame(notebook)
        self.tab_examples = ttk.Frame(notebook)

        notebook.add(self.tab_solver, text="Solver")
        notebook.add(self.tab_examples, text="Examples")

        self.build_solver_tab()
        self.build_ode_examples_tab()

    def build_solver_tab(self):
        tab = self.tab_solver

        main_frame = ttk.Frame(tab)
        main_frame.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.LabelFrame(main_frame, text="ODE Definition")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        right_frame = ttk.LabelFrame(main_frame, text="Solution & Plot")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))

        ttk.Label(left_frame, text="Choose ODE type:", style="SubHeader.TLabel").pack(anchor=tk.W)
        self.ode_type = tk.StringVar(value="first_linear")

        types = [
            ("First-order linear: y' + p(x)*y = q(x)", "first_linear"),
            ("First-order separable: dy/dx = f(x)*g(y)", "first_separable"),
            ("Second-order linear (constant coefficients): a*y'' + b*y' + c*y = f(x)", "second_linear")
        ]

        for text, val in types:
            ttk.Radiobutton(
                left_frame, text=text, variable=self.ode_type, value=val,
                command=self.update_form
            ).pack(anchor=tk.W)

        self.params_frame = ttk.LabelFrame(left_frame, text="Parameters")
        self.params_frame.pack(fill=tk.BOTH, expand=True, pady=10)

        self.build_first_linear_form()

        self.solve_button = ttk.Button(
            left_frame, text="Solve ODE and Plot", style="Accent.TButton",
            command=self.solve_ode
        )
        self.solve_button.pack(fill=tk.X, pady=10)

        self.text_solution = tk.Text(
            right_frame, 
            width=50, 
            height=10, 
            font=("Consolas", 10),
            bg="#101820",
            fg="#FFFFFF"
        )
        self.text_solution.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        self.fig = Figure(figsize=(5, 3), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("Solution Plot (example curve)")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y(x)")

        self.canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)


    def clear_params_frame(self):
        for widget in self.params_frame.winfo_children():
            widget.destroy()

    def build_first_linear_form(self):
        """
        First-order linear ODE:
            y' + p(x)*y = q(x)
        """
        self.clear_params_frame()
        ttk.Label(
            self.params_frame,
            text="First-order linear: y' + p(x)*y = q(x)",
            style="SubHeader.TLabel"
        ).pack(anchor=tk.W, pady=(0, 5))

        row1 = ttk.Frame(self.params_frame)
        row1.pack(fill=tk.X, pady=5)
        ttk.Label(row1, text="p(x) =").pack(side=tk.LEFT)
        self.entry_p = ttk.Entry(row1, width=25)
        self.entry_p.pack(side=tk.LEFT, padx=5)
        self.entry_p.insert(0, "x")  

        row2 = ttk.Frame(self.params_frame)
        row2.pack(fill=tk.X, pady=5)
        ttk.Label(row2, text="q(x) =").pack(side=tk.LEFT)
        self.entry_q = ttk.Entry(row2, width=25)
        self.entry_q.pack(side=tk.LEFT, padx=5)
        self.entry_q.insert(0, "exp(x)")  

        row3 = ttk.Frame(self.params_frame)
        row3.pack(fill=tk.X, pady=5)
        ttk.Label(row3, text="Plot x from").pack(side=tk.LEFT)
        self.entry_xmin = ttk.Entry(row3, width=7)
        self.entry_xmin.pack(side=tk.LEFT, padx=2)
        self.entry_xmin.insert(0, "0")
        ttk.Label(row3, text="to").pack(side=tk.LEFT)
        self.entry_xmax = ttk.Entry(row3, width=7)
        self.entry_xmax.pack(side=tk.LEFT, padx=2)
        self.entry_xmax.insert(0, "5")

    def build_first_separable_form(self):
        """
        First-order separable ODE:
            dy/dx = f(x)*g(y)
        """
        self.clear_params_frame()
        ttk.Label(
            self.params_frame,
            text="First-order separable: dy/dx = f(x)*g(y)",
            style="SubHeader.TLabel"
        ).pack(anchor=tk.W, pady=(0, 5))

        row1 = ttk.Frame(self.params_frame)
        row1.pack(fill=tk.X, pady=5)
        ttk.Label(row1, text="f(x) =").pack(side=tk.LEFT)
        self.entry_fx = ttk.Entry(row1, width=25)
        self.entry_fx.pack(side=tk.LEFT, padx=5)
        self.entry_fx.insert(0, "x")

        row2 = ttk.Frame(self.params_frame)
        row2.pack(fill=tk.X, pady=5)
        ttk.Label(row2, text="g(y) =").pack(side=tk.LEFT)
        self.entry_gy = ttk.Entry(row2, width=25)
        self.entry_gy.pack(side=tk.LEFT, padx=5)
        self.entry_gy.insert(0, "y")

        row3 = ttk.Frame(self.params_frame)
        row3.pack(fill=tk.X, pady=5)
        ttk.Label(row3, text="Plot x from").pack(side=tk.LEFT)
        self.entry_xmin = ttk.Entry(row3, width=7)
        self.entry_xmin.pack(side=tk.LEFT, padx=2)
        self.entry_xmin.insert(0, "0")
        ttk.Label(row3, text="to").pack(side=tk.LEFT)
        self.entry_xmax = ttk.Entry(row3, width=7)
        self.entry_xmax.pack(side=tk.LEFT, padx=2)
        self.entry_xmax.insert(0, "5")

    def build_second_linear_form(self):
        """
        Second-order linear ODE with constant coefficients:
            a*y'' + b*y' + c*y = f(x)
        """
        self.clear_params_frame()
        ttk.Label(
            self.params_frame,
            text="Second-order: a*y'' + b*y' + c*y = f(x)",
            style="SubHeader.TLabel"
        ).pack(anchor=tk.W, pady=(0, 5))

        row1 = ttk.Frame(self.params_frame)
        row1.pack(fill=tk.X, pady=5)
        ttk.Label(row1, text="a =").pack(side=tk.LEFT)
        self.entry_a = ttk.Entry(row1, width=7)
        self.entry_a.pack(side=tk.LEFT, padx=2)
        self.entry_a.insert(0, "1")

        ttk.Label(row1, text="b =").pack(side=tk.LEFT)
        self.entry_b = ttk.Entry(row1, width=7)
        self.entry_b.pack(side=tk.LEFT, padx=2)
        self.entry_b.insert(0, "0")

        ttk.Label(row1, text="c =").pack(side=tk.LEFT)
        self.entry_c = ttk.Entry(row1, width=7)
        self.entry_c.pack(side=tk.LEFT, padx=2)
        self.entry_c.insert(0, "1")

        row2 = ttk.Frame(self.params_frame)
        row2.pack(fill=tk.X, pady=5)
        ttk.Label(row2, text="f(x) =").pack(side=tk.LEFT)
        self.entry_fx2 = ttk.Entry(row2, width=25)
        self.entry_fx2.pack(side=tk.LEFT, padx=5)
        self.entry_fx2.insert(0, "0")  

        row3 = ttk.Frame(self.params_frame)
        row3.pack(fill=tk.X, pady=5)
        ttk.Label(row3, text="Plot x from").pack(side=tk.LEFT)
        self.entry_xmin = ttk.Entry(row3, width=7)
        self.entry_xmin.pack(side=tk.LEFT, padx=2)
        self.entry_xmin.insert(0, "0")
        ttk.Label(row3, text="to").pack(side=tk.LEFT)
        self.entry_xmax = ttk.Entry(row3, width=7)
        self.entry_xmax.pack(side=tk.LEFT, padx=2)
        self.entry_xmax.insert(0, "10")

    def update_form(self):
        t = self.ode_type.get()
        if t == "first_linear":
            self.build_first_linear_form()
        elif t == "first_separable":
            self.build_first_separable_form()
        elif t == "second_linear":
            self.build_second_linear_form()


    def solve_ode(self):
        self.text_solution.delete("1.0", tk.END)
        self.ax.clear()
        self.ax.set_title("Solution Plot (example curve)")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y(x)")

        ode_type = self.ode_type.get()
        x = self.x
        y = self.y_func(x)

        try:
            xmin = float(self.entry_xmin.get())
            xmax = float(self.entry_xmax.get())
            if xmax <= xmin:
                raise ValueError("xmax must be greater than xmin.")
        except Exception as e:
            messagebox.showerror("Plot Range Error", str(e))
            return

        try:
            if ode_type == "first_linear":
                p_str = self.entry_p.get()
                q_str = self.entry_q.get()
                p = sp.sympify(
                    p_str, {"x": x, "exp": sp.exp, "sin": sp.sin, "cos": sp.cos}
                )
                q = sp.sympify(
                    q_str, {"x": x, "exp": sp.exp, "sin": sp.sin, "cos": sp.cos}
                )
                ode = sp.Eq(sp.diff(y, x) + p*y, q)
                sol = sp.dsolve(ode)

            elif ode_type == "first_separable":
                fx_str = self.entry_fx.get()
                gy_str = self.entry_gy.get()
                fx = sp.sympify(
                    fx_str, {"x": x, "exp": sp.exp, "sin": sp.sin, "cos": sp.cos}
                )
                y_symbol = sp.symbols('y')
                gy_temp = sp.sympify(gy_str, {"y": y_symbol})
                gy = gy_temp.subs(y_symbol, y)
                ode = sp.Eq(sp.diff(y, x), fx * gy)
                sol = sp.dsolve(ode)

            elif ode_type == "second_linear":
                a = float(self.entry_a.get())
                b = float(self.entry_b.get())
                c = float(self.entry_c.get())
                fx_str = self.entry_fx2.get()
                f = sp.sympify(
                    fx_str, {"x": x, "exp": sp.exp, "sin": sp.sin, "cos": sp.cos}
                )
                ode = sp.Eq(a*sp.diff(y, x, 2) + b*sp.diff(y, x) + c*y, f)
                sol = sp.dsolve(ode)

            else:
                raise ValueError("Unknown ODE type.")

            self.text_solution.insert(tk.END, "Symbolic solution:\n")
            self.text_solution.insert(tk.END, str(sol) + "\n")

            rhs = sol.rhs  
            const_syms = [s for s in rhs.free_symbols if str(s).startswith("C")]
            for cst in const_syms:
                rhs = rhs.subs(cst, 0)

            f_lambd = sp.lambdify(x, rhs, "numpy")
            xs = np.linspace(xmin, xmax, 400)
            try:
                ys = f_lambd(xs)
                self.ax.plot(xs, ys)
            except Exception:
                pass

            self.ax.grid(True)
            self.canvas.draw()

        except Exception as e:
            messagebox.showerror("Solve Error", str(e))


    def build_ode_examples_tab(self):
        tab = self.tab_examples

        ttk.Label(
            tab,
            text="Examples – click to auto-fill, solve, and plot:",
            style="SubHeader.TLabel"
        ).pack(anchor=tk.W, pady=(0, 10), padx=5)

        btn_frame = ttk.Frame(tab)
        btn_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        ttk.Button(
            btn_frame, text="First-order Linear Example (y' + x y = e^x)",
            style="Primary.TButton",
            command=self.example_first_linear
        ).pack(fill=tk.X, pady=4)

        ttk.Button(
            btn_frame, text="Separable Example (dy/dx = x y)",
            style="Primary.TButton",
            command=self.example_separable
        ).pack(fill=tk.X, pady=4)

        ttk.Button(
            btn_frame, text="Second-order Example (y'' + y = 0)",
            style="Primary.TButton",
            command=self.example_second_order
        ).pack(fill=tk.X, pady=4)

    def example_first_linear(self):
        self.ode_type.set("first_linear")
        self.update_form()
        self.entry_p.delete(0, tk.END)
        self.entry_p.insert(0, "x")
        self.entry_q.delete(0, tk.END)
        self.entry_q.insert(0, "exp(x)")
        self.entry_xmin.delete(0, tk.END)
        self.entry_xmin.insert(0, "0")
        self.entry_xmax.delete(0, tk.END)
        self.entry_xmax.insert(0, "5")
        self.solve_ode()

    def example_separable(self):
        self.ode_type.set("first_separable")
        self.update_form()
        self.entry_fx.delete(0, tk.END)
        self.entry_fx.insert(0, "x")
        self.entry_gy.delete(0, tk.END)
        self.entry_gy.insert(0, "y")
        self.entry_xmin.delete(0, tk.END)
        self.entry_xmin.insert(0, "0")
        self.entry_xmax.delete(0, tk.END)
        self.entry_xmax.insert(0, "5")
        self.solve_ode()

    def example_second_order(self):
        self.ode_type.set("second_linear")
        self.update_form()
        self.entry_a.delete(0, tk.END)
        self.entry_a.insert(0, "1")
        self.entry_b.delete(0, tk.END)
        self.entry_b.insert(0, "0")
        self.entry_c.delete(0, tk.END)
        self.entry_c.insert(0, "1")
        self.entry_fx2.delete(0, tk.END)
        self.entry_fx2.insert(0, "0")
        self.entry_xmin.delete(0, tk.END)
        self.entry_xmin.insert(0, "0")
        self.entry_xmax.delete(0, tk.END)
        self.entry_xmax.insert(0, "10")
        self.solve_ode()



class HomeFrame(ttk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent)
        self.controller = controller
        self['padding'] = (20, 20, 20, 20)

        container = ttk.Frame(self)
        container.place(relx=0.5, rely=0.5, anchor="center")

        title = ttk.Label(
            container,
            text="Linear Project",
            style="Title.TLabel"
        )
        title.pack(pady=(0, 5))

        student_label = ttk.Label(
            container,
            text="developed by : lelian Mohammad",
            style="SubHeader.TLabel"
        )
        student_label.pack(pady=(0, 15))

        subtitle = ttk.Label(
            container,
            text="Choose a module to start:",
            style="SubHeader.TLabel"
        )
        subtitle.pack(pady=(0, 20))

        btn_la = ttk.Button(
            container,
            text="Part A – Linear Algebra Toolkit",
            style="Accent.TButton",
            command=lambda: controller.show_frame("LinearAlgebraFrame")
        )
        btn_la.pack(fill=tk.X, pady=5, ipady=5)

        btn_ode = ttk.Button(
            container,
            text="Part B – Differential Equations Solver",
            style="Primary.TButton",
            command=lambda: controller.show_frame("ODESolverFrame")
        )
        btn_ode.pack(fill=tk.X, pady=5, ipady=5)

        footer = ttk.Label(
            container,
            text="Developed for Linear Algebra & Differential Equations project",
            style="Footer.TLabel"
        )
        footer.pack(pady=(20, 0))



class LinearProjectApp(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Linear Project")
        try:
            self.state("zoomed")
        except Exception:
            self.attributes("-fullscreen", True)

        self.configure(bg="#101820")

        self.setup_style()

        container = ttk.Frame(self)
        container.pack(fill=tk.BOTH, expand=True)
        container.rowconfigure(0, weight=1)
        container.columnconfigure(0, weight=1)

        self.frames = {}
        for F in (HomeFrame, LinearAlgebraFrame, ODESolverFrame):
            frame = F(parent=container, controller=self)
            self.frames[F.__name__] = frame
            frame.grid(row=0, column=0, sticky="nsew")

        self.show_frame("HomeFrame")

        self.bind("<Escape>", self.exit_fullscreen)

    def setup_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        bg_main = "#101820"
        fg_text = "#FFFFFF"
        accent = "#4CAF50"
        primary = "#2196F3"
        subtle = "#9E9E9E"

        style.configure(".", background=bg_main, foreground=fg_text, font=("Segoe UI", 10))
        style.configure("TFrame", background=bg_main)
        style.configure("TLabelFrame", background=bg_main, foreground=fg_text)
        style.configure("TLabel", background=bg_main, foreground=fg_text)
        style.configure("Header.TLabel", font=("Segoe UI Semibold", 16))
        style.configure("SubHeader.TLabel", font=("Segoe UI", 11))
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 28))
        style.configure("Footer.TLabel", font=("Segoe UI", 9), foreground=subtle)

        style.configure(
            "Primary.TButton",
            font=("Segoe UI", 10),
            padding=6,
            background=primary,
            foreground="#FFFFFF"
        )
        style.map(
            "Primary.TButton",
            background=[("active", "#1976D2")]
        )

        style.configure(
            "Accent.TButton",
            font=("Segoe UI Semibold", 11),
            padding=8,
            background=accent,
            foreground="#FFFFFF"
        )
        style.map(
            "Accent.TButton",
            background=[("active", "#388E3C")]
        )

    def show_frame(self, name: str):
        frame = self.frames[name]
        frame.tkraise()

    def exit_fullscreen(self, event=None):
        self.attributes("-fullscreen", False)


if __name__ == "__main__":
    app = LinearProjectApp()
    app.mainloop()