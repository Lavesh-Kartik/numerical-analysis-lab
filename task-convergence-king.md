# Implementation Plan: The Refined Convergence King

## Decisions from Socratic Gate
1. **SymPy Input:** 
   - Strict but forgiving parsing. Add real-time LaTeX preview `st.latex()` for user verification.
2. **Data Entry:** 
   - Default: `st.data_editor` horizontally spanning table.
   - Fallback: Optional CSV upload section in an expander.
3. **Iterations & Limits:** 
   - Sidebar slider for Maximum Iterations (capped at 100).
   - Abort tracking visually if iterations exceed Max.
4. **Graph Clamping:** 
   - Dynamically compute standard (y-min, y-max) bounds based on the initial zoom (bracket bounds or x₀ ± δ) and strongly clamp Plotly vertical ranges to prevent visual squashing.
5. **Difference Tables:** 
   - Render wide difference tables in Streamlit as `st.dataframe` to allow horizontal scrolling smoothly.

## Phases
### Phase 1: Environment Setup
- [x] Create project structure
- [x] Initialize venv and install `streamlit`, `numpy`, `plotly`, `sympy`
- [x] Setup `.streamlit/config.toml` (Theme config)

### Phase 2: Math Engine (`logic.py`)
- [ ] Implement SymPy parsing helper with standard transformations.
- [ ] `RootFinder` class: Step-by-step history tracking, absolute/relative error computation for bracket & open methods.
- [ ] `Interpolator` class: Difference tables computation (Forward, Backward, Divided) and Lagrange polynomial extraction.

### Phase 3: The Interface (`app.py`)
- [ ] Sidebar layout with Max Iterations, variable definition (x), and theme config.
- [ ] Tab routing: Root-Finding vs Interpolation.
- [ ] LaTeX preview hook for inputted expressions.

### Phase 4: Visualization
- [ ] Integrate Plotly for function and step-by-step tangents overlay.
- [ ] Develop interactive iteration scrubber slider binding for Step visualization.

### Phase 5: Styling
- [ ] Apply `styles.css` for classy, academic polish.
