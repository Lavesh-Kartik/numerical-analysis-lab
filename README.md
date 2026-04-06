# Numerical Analysis Lab

**Numerical Analysis Lab** is a professional, high-performance web application designed to visualize and compute essential numerical methods. Built with **Streamlit**, **Plotly**, and **SymPy**, it provides a clean, minimalistic interface for engineers, researchers, and students to explore complex mathematical behaviors.

## 🚀 Features

### 1. Root-Finding Engine
Determine the roots of non-linear equations with real-time visualization of convergence.
- **Algorithms**: Bisection, Newton-Raphson, Secant, and Regula Falsi.
- **Interactive Timeline**: Scrub through iterations to see exactly how the algorithm converges on the root.
- **Logarithmic Decay Chart**: Visualize the error reduction rate across different methods.

### 2. Interpolation Constructor
Construct beautiful interpolating polynomials from discrete data points.
- **Methods**: Lagrange, Newton Divided Difference, Forward Difference, and Backward Difference.
- **Dynamic Data Source**: Input points manually in a clean table or generate them directly from an $f(x)$ function.
- **Point Evaluation**: Instantly evaluate the resulting polynomial $P(x)$ at any specific value.

### 3. Theory & Topologies
- Comprehensive mathematical breakdown for every algorithm.
- Native LaTeX rendering for all formulas.
- Strengths and weaknesses analysis to help choose the right method for your problem.

## 🛠️ Tech Stack
- **Frontend**: Streamlit (with Custom CSS styling)
- **Math Engine**: NumPy, SciPy, SymPy
- **Visualization**: Plotly Interactive Charts

## 📦 Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd numerical-analysis-lab
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

## 🎨 Design Philosophy
The application follows a **Minimalist Dark Mode** aesthetic. It uses a bronze and charcoal color palette to reduce eye strain while maintaining a premium, high-tech feel. Interactive elements are isolated into a 40/60 split layout to ensure maximum clarity between inputs and results.

---
Developed with precision for numerical excellence.
