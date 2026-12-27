# Lesson 00. The whole journey, with one hanging bar

A brain sags when the skull is opened. How far? Answering that takes physics, mathematics and computer techniques, and it is easy to get lost in them. This lesson goes through all of them once, with an object simple enough to check by hand: a soft bar that hangs from its top end and stretches under its own weight.

Six levels, and each one exists because the level before it gets stuck:

| Level | Question | Why it is not enough |
|---|---|---|
| 1. Continuum physics | Which law does the bar obey? | Only simple shapes have a formula as solution |
| 2. Discretized physics | How do we get a finite number of equations? | Soft tissue deforms so much that the equations become nonlinear |
| 3. Computed physics | How do we solve nonlinear equations? | Too slow for real time |
| 4. Accelerated physics | Which unknowns do we really need? | The remaining work is still done element by element |
| 5. Computer techniques | How does the computer do the same work faster? | Results must be stored and found again |
| 6. Data handling | How do we keep results usable? | – |

You need derivatives, integrals and matrices. Everything else is explained here. Run the script beside this text to reproduce every computed number:

```bash
uv run python course/00_the_whole_journey.py
```

Your times will differ from the ones below. The other numbers should agree, apart from round-off.

**Symbols**

| Symbol | Meaning | Unit |
|---|---|---|
| $x$ | distance from the top, measured before deformation | mm |
| $u(x)$ | displacement: how far the point $x$ moves down | mm |
| $L$, $A$ | length and cross-section area | mm, mm² |
| $E$ | Young's modulus, the stiffness of the material | Pa |
| $\rho$, $g$ | density, gravity | g/mm³, mm/s² |

The bar has $L$ = 100 mm and $g$ = 9810 mm/s². We use silicone ($E$ = 21000 Pa, $\rho$ = 1100·10⁻⁶ g/mm³) and brain ($E$ = 2500 Pa, $\rho$ = 1040·10⁻⁶ g/mm³). In mm–g–s units, stress comes out in Pa directly.

---

## Level 1. Continuum physics

Three statements describe the bar.

**1. Strain: how much is the material stretched?** Take two points a small distance $dx$ apart. If both move by the same amount, nothing is stretched. Only the *difference* in displacement counts, so
$$\varepsilon = \frac{du}{dx}$$
A strain of 0.05 means 5 % longer.

**2. Stress: how strongly does the material pull back?** Stress $\sigma$ is force per area. For small strain it is proportional to the strain (Hooke's law):
$$\sigma = E\,\varepsilon$$

**3. Equilibrium: do the forces balance?** Cut out a slice between $x$ and $x+dx$. The material below pulls it down with $A\,\sigma(x+dx)$, the material above pulls it up with $A\,\sigma(x)$, and it weighs $\rho g A\,dx$. At rest these add to zero:
$$A\,\sigma(x+dx) - A\,\sigma(x) + \rho g A\,dx = 0$$
Divide by $A\,dx$ and let $dx$ go to zero:
$$\frac{d\sigma}{dx} + \rho g = 0$$

Put the three together:
$$E\,\frac{d^2u}{dx^2} + \rho g = 0$$

**Solve it.** Integrate once. The free end carries nothing, so $\sigma(L)=0$ and
$$\sigma(x) = \rho g\,(L-x)$$
In words: each point carries the weight hanging below it. Divide by $E$ and integrate again, with $u(0)=0$ at the fixed top:
$$u(x) = \frac{\rho g}{E}\left(Lx - \frac{x^2}{2}\right), \qquad u(L) = \frac{\rho g L^2}{2E}$$

**Numbers for silicone.** $\rho g$ = 1100·10⁻⁶ · 9810 = 10.791 Pa/mm. The stress at the top is 10.791 · 100 = 1079.1 Pa, the strain there is 1079.1 / 21000 = 5.1 %, and the end drops by 10.791 · 100² / (2 · 21000) = **2.569 mm**.

> **What forces the next level.** The equation holds at *every* point $x$, and there are infinitely many. We were lucky: for a bar, $u$ is a simple parabola. For a brain, no such formula is known.

---

## Level 2. Discretized physics

### The idea

A computer can only handle a finite list of numbers. So we choose some points, called **nodes**, and compute the displacement only there. Between two nodes we *assume* a straight line. The piece between two nodes is an **element**.

This creates a problem. A straight line has no curvature, so inside an element $d^2u/dx^2 = 0$, while the equation demands $-\rho g/E$. A straight-line solution cannot satisfy it at every point.

### The weak form: ask for less

Do not demand balance at every point. Demand it *on average*, for many different ways of averaging. Multiply the equilibrium equation by a weight function $w(x)$ and integrate:
$$\int_0^L w\left(E\,u'' + \rho g\right)dx = 0$$

Integrate the first term by parts:
$$\int_0^L w\,E\,u''\,dx = \Big[w\,E\,u'\Big]_0^L - \int_0^L w'\,E\,u'\,dx$$

The bracket disappears: at $x=L$ the stress $E\,u'$ is zero, and at $x=0$ we only use functions with $w=0$, because the displacement there is already known. What remains is the **weak form**:
$$\int_0^L w'\,E\,u'\,dx = \int_0^L w\,\rho g\,dx$$

The second derivative is gone, and straight lines are now allowed. You can also read this as physics. If $w$ is a small imagined movement, the left side is the work done against the stress and the right side is the work done by gravity. This is the *principle of virtual work*.

### One element

An element has length $h$ and end displacements $u_a$ and $u_b$. Its strain is constant: $(u_b-u_a)/h$. Take for $w$ the straight line that is 1 at one end and 0 at the other, so $w' = \pm 1/h$. Per unit of area, the left side of the weak form becomes
$$\frac{E}{h}\begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix}\begin{bmatrix}u_a\\ u_b\end{bmatrix}$$
The matrix with its factor is the **element stiffness matrix** $\boldsymbol k_e$. It is a spring with stiffness $E/h$. The right side gives half of the element's weight, $\rho g h/2$, to each end.

### Two elements by hand

Silicone, $h$ = 50 mm, nodes 0 (top), 1 (middle), 2 (end).

- Spring stiffness: $E/h$ = 21000 / 50 = 420 Pa/mm.
- Weight of one element per area: 10.791 · 50 = 539.55 Pa.
- Node 1 belongs to both elements. It gets two halves: 539.55. Node 2 gets one half: 269.78.

Adding the element matrices at the shared node is called **assembly**. Node 0 is fixed, so its row and column drop out:
$$420\begin{bmatrix}2 & -1\\ -1 & 1\end{bmatrix}\begin{bmatrix}u_1\\ u_2\end{bmatrix} = \begin{bmatrix}539.55\\ 269.78\end{bmatrix}$$

Add the two rows: $420\,u_1 = 809.33$, so $u_1$ = 1.927 mm. The second row gives $u_2 = u_1 + 269.78/420$ = **2.569 mm**. This is the exact answer from level 1.

### Where is the error?

The displacement at the nodes is right, but the stress is not. The top element has one constant stress, 420 · 1.927 = 809 Pa. The true value at the top is 1079 Pa.

| Elements | End displacement | Stress in the top element | Error against the true value at the top |
|---:|---:|---:|---:|
| 1 | 2.5693 mm | 539.5 Pa | −50 % |
| 2 | 2.5693 mm | 809.3 Pa | −25 % |
| 4 | 2.5693 mm | 944.2 Pa | −12.5 % |
| 8 | 2.5693 mm | 1011.7 Pa | −6.3 % |

Halving $h$ halves the stress error. **Remember this for every later simulation: displacement can look perfect while stress is still poor.** Exact displacement at the nodes is a special gift of this 1D problem and does not carry over to 3D.

### The same in 3D

In `psierra` the lines become tetrahedra with 4 nodes (`Tet4`), and each node moves in three directions. The steps stay the same:

| Step | In this lesson | In the package |
|---|---|---|
| Element stiffness | $\boldsymbol k_e$ | [`Tet4Linear`](../src/psierra/element/tet4_linear.py) |
| Assembly | add at shared nodes | [`SolidDomain.assemble_stiffness_matrix`](../src/psierra/domain/solid.py) |
| Fix the top | drop node 0 | [`DirichletConstraint`](../src/psierra/boundary/dirichlet.py) |
| Weight | halves to the nodes | [`GravityLoad`](../src/psierra/boundary/load.py) |
| Solve | by hand | [`LinearStaticAnalysis`](../src/psierra/analysis/linear_static.py) |

| Tetrahedra | End displacement | Error |
|---:|---:|---:|
| 25 | 2.5645 mm | −0.19 % |
| 200 | 2.5682 mm | −0.04 % |
| 1600 | 2.5689 mm | −0.01 % |

> **What forces the next level.** Silicone stretched by 5 %. Put in the brain values and level 1 predicts a strain of 41 % and an end displacement of 20.405 mm. Hooke's law and $\varepsilon = du/dx$ were made for *small* strain, so this number cannot be trusted.

---

## Level 3. Computed physics

### What changes

For large deformation, the internal force is no longer "matrix times displacement". The resistance depends on how far the bar is already stretched. We write the internal force as a function $\boldsymbol f_{int}(\boldsymbol u)$ and look for the displacement that balances the load:
$$\boldsymbol f_{int}(\boldsymbol u) = \boldsymbol f_{ext}$$
There is no direct way to solve this, because the stiffness needed to find $\boldsymbol u$ depends on $\boldsymbol u$ itself.

### Newton's method

Guess, measure the error, correct, repeat.

1. The **residual** $\boldsymbol r = \boldsymbol f_{ext} - \boldsymbol f_{int}(\boldsymbol u)$ is the force that is not balanced yet.
2. Near the present guess, treat the bar as linear. Its stiffness there is the **tangent stiffness** $\boldsymbol K = \partial \boldsymbol f_{int}/\partial \boldsymbol u$.
3. Solve $\boldsymbol K\,\Delta\boldsymbol u = \boldsymbol r$ and add $\Delta\boldsymbol u$ to the guess.

**By hand first.** Find $u$ with $u + u^2 = 2$. The tangent is $1 + 2u$. Start at $u=0$:

| Step | $u$ | Residual $2-u-u^2$ | Tangent | Correction |
|---:|---:|---:|---:|---:|
| 0 | 0 | 2 | 1 | 2 |
| 1 | 2 | −4 | 5 | −0.8 |
| 2 | 1.2 | −0.64 | 3.4 | −0.188 |
| 3 | 1.012 | −0.035 | 3.02 | −0.012 |
| 4 | 1.000 | | | |

The first step jumped too far, then the error collapsed.

**The bar**, with brain stiffness and 5400 tetrahedra ([`Tet4TotalLagrangian`](../src/psierra/element/tet4_total_lagrangian.py) with [`NeoHookean`](../src/psierra/material/neohookean.py) material):

| Iteration | Relative residual | End displacement |
|---:|---:|---:|
| 0 | 1 | 0 mm |
| 1 | 5·10⁻¹ | 20.404 mm |
| 2 | 2·10⁻¹ | 30.783 mm |
| 3 | 2·10⁻² | 33.505 mm |
| 4 | 3·10⁻⁴ | 33.726 mm |
| 5 | 6·10⁻⁸ | 33.728 mm |
| 6 | 2·10⁻¹³ | 33.728 mm |

Two things to see:

- **The first iteration is the linear answer**, 20.4 mm. The large-deformation answer is 33.7 mm. The linear model was wrong by 40 % and gave no warning.
- **The end goes very fast.** From iteration 4 to 5 the exponent roughly doubles. This *quadratic convergence* is Newton's signature. When it is missing, the tangent often does not match the force, which is a bug worth looking for.

![Undeformed bar, linear answer, large-deformation answer](images/00_bars.png)

The lesson uses a bare Newton loop so that you can read it. Real problems need more: load in steps, shorten a step that makes things worse, handle contact. That is [`NonlinearStaticAnalysis`](../src/psierra/analysis/nonlinear_static.py).

> **What forces the next level.** A solve like this took about 300 ms. A display needs 30 pictures per second, so 33 ms each. Haptic feedback needs up to 1000 per second, so 1 ms. And a brain mesh is many times larger than this bar.

---

## Level 4. Accelerated physics

### The idea

The bar has 4410 unknowns. But if you watch it under more and more weight, it always does nearly the same thing: it stretches. Its shapes differ little from each other.

So compute a few shapes beforehand, and later search only among mixtures of them:
$$\boldsymbol u \approx \boldsymbol\Phi\,\boldsymbol u_r$$
Each column of $\boldsymbol\Phi$ is one shape, called a **mode**. $\boldsymbol u_r$ says how much of each to use. With 2 modes, there are 2 unknowns instead of 4410.

**Where do the modes come from?** Solve the full model for some loads and store the results, called **snapshots**. The singular value decomposition (SVD) then finds the shapes that describe all snapshots best, most important first. This method is POD, *proper orthogonal decomposition* ([`SnapshotManager.compute_basis`](../src/psierra/reduction/snapshots.py)).

**What happens to the equations?** There are now 4410 equations for 2 unknowns, too many to satisfy. Ask for less again, as in the weak form: the residual only has to vanish as seen by the modes,
$$\boldsymbol\Phi^T\left(\boldsymbol f_{ext} - \boldsymbol f_{int}(\boldsymbol\Phi\,\boldsymbol u_r)\right) = \boldsymbol 0$$
Newton's method then solves a 2 × 2 system with the matrix $\boldsymbol\Phi^T\boldsymbol K\,\boldsymbol\Phi$.

### Experiment: it works

Train with 25, 50, 75 and 100 % of the weight. Test with 60 %, which was not in the training:

| Unknowns | Displacement error | Time |
|---:|---:|---:|
| 4410 (full) | – | about 310 ms |
| 1 | 2.2 % | about 120 ms |
| 2 | 0.005 % | about 120 ms |
| 3 | 0.002 % | about 120 ms |

### Experiment: it fails

Now turn gravity sideways, with only 5 % of its strength. The full model bends by 61.3 mm. The reduced model answers **0.000 mm, an error of 100 %**, with 1, 2 or 3 modes.

Every training shape was a vertical stretch. No mixture of stretches gives a bend. Worse, the reduced solver reports success: seen through the modes, the sideways load is almost zero, so its residual is tiny.

> **A reduced model only knows what it was trained on, and it cannot tell you that it does not know.** This is why reduced models must be compared with the full model on loads that resemble their use.

### What forces the next level

From 4410 unknowns to 2, you might expect a 1000 times faster solve. It was only about 2.5 times faster. The 2 × 2 system costs almost nothing, but to build it we still visited all 5400 elements in every iteration.

There are two ways out. **Hyper-reduction** is more physics: evaluate only a few well-chosen elements and give each a larger weight ([`docs/09`](../docs/09_energy_conserving_hyper_reduction_ecsw.md)). The other way is to make each element cheaper, and that is the next level.

---

## Level 5. Computer techniques

Here the physics does not change. The same numbers are produced by different work.

### Do not store zeros: sparse matrices

A node only feels its neighbours. In the matrix $\boldsymbol K$ of the bar, a row has 4410 places but only about 33 of them are stored. Everything else is zero, because those nodes share no element.

By hand: 4410 × 4410 numbers of 8 bytes are 155.6 MB. A **sparse matrix** stores only the nonzero values and their positions:

| | Memory | Solve |
|---|---:|---:|
| Dense, all entries | 155.6 MB | about 300 ms |
| Sparse | 1.8 MB | about 34 ms |

The two solutions differ by a relative 10⁻¹³, which is round-off.

The gap grows with the mesh. Ten times more nodes need 100 times more dense memory, but only about ten times more sparse memory.

### Do not repeat the overhead: work in blocks

The obvious way to compute 5400 element matrices is a Python loop. In each round Python looks up functions, checks types and creates small arrays, and only then does a little arithmetic. Most of the time goes into the preparation.

NumPy can take many elements in one call, so that the preparation happens once per block. This is **vectorization**:

| | Time |
|---|---:|
| 5400 elements, one by one | about 520 ms |
| The same in blocks, with assembly included | about 17 ms |

About 30 times faster with the same formulas. `psierra` uses blocks of 1024 elements ([`SolidDomain`](../src/psierra/domain/solid.py)) rather than everything at once, which limits the size of the temporary arrays.

### Numbers are not exact

A computer stores about 16 significant digits. This is why the residual in level 3 stops near 10⁻¹³ and never reaches zero. A tolerance of 10⁻²⁰ would let the loop run forever. A good tolerance is far above round-off and far below the accuracy you need.

---

## Level 6. Data handling

The four training solves took far longer than one reduced solve. Nobody wants to repeat them every morning, so they are saved. Three habits matter:

- **Choose the format by its use.** `bar.vtu` holds mesh, displacement and stress for viewing in ParaView. `snapshots.npz` holds plain arrays for computing. Read back, they are identical bit for bit.
- **Store the conditions with the data.** The snapshots belong to one stiffness and one density. The file contains both. Without them, someone will later use brain snapshots for silicone, and level 4 showed that such a mistake can stay silent.
- **Know what can be made again.** Snapshots can be recomputed from the script. A patient's scan cannot.

---

## The journey in one line each

1. **Physics**: each slice of the bar is in balance.
2. **Discretize**: ask for balance on average, and infinitely many equations become a matrix.
3. **Compute**: large deformation makes it nonlinear, and Newton solves it by repeated correction.
4. **Accelerate**: few shapes are enough, as long as the training contained them.
5. **Use the computer well**: no zeros, no repeated overhead.
6. **Keep the data**: together with the conditions it belongs to.

Each step replaced something by something simpler, and each has its own error. When a result looks wrong, ask which level caused it.

**What this lesson left out.** Poisson's ratio is 0 here, so that the linear 3D bar matches the 1D formula. Real brain is nearly incompressible, and simple tetrahedra then become much too stiff (*locking*). Motion over time and contact are also missing. They need lessons of their own.

---

## Questions

Try each one before opening the answer.

**1.** The bar becomes twice as long. How much further does its end drop?

<details><summary>Answer</summary>

Four times as far, since $u(L) = \rho g L^2/(2E)$. A longer bar has more material that stretches, and also more weight pulling on it. The thickness $A$ does not appear: a thicker bar is heavier and stronger in the same proportion.
</details>

**2.** With one element, the end displacement is exact and the stress at the top is wrong by 50 %. How can both be true?

<details><summary>Answer</summary>

The element has one constant stress, 539.5 Pa. That is the *average* of the true stress, which runs from 1079 Pa at the top to 0 at the end. The end displacement depends on the average strain, so it comes out right. The value at the top does not.
</details>

**3.** Someone shows you a converged simulation with a residual of 10⁻¹². Is the result correct?

<details><summary>Answer</summary>

Not necessarily. It only says that the chosen equations were solved. The linear bar solves its equations perfectly and is wrong by 40 %. The reduced model under sideways load has a tiny residual and is wrong by 100 %. The mesh, the material and the training need their own checks.
</details>

**4.** You need the reduced model to handle sideways gravity as well. What do you change?

<details><summary>Answer</summary>

The training. Add full solves with sideways gravity, then compute new modes. More modes from the old snapshots do not help, because no old snapshot contains bending.

Try it in `level_4_accelerated`: add sideways loads of 1, 2, 3 and 5 % to the four old ones and test with 4 %. The error should fall to about 0.25 % with 3 modes and 0.02 % with 5.

Do not go to 6 %. The bare Newton loop of this lesson then takes a first step so large that an element turns inside out, and it stops with an error. This is why real solvers apply the load in steps. (These numbers come from a separate run, not from the lesson's script.)
</details>

**5.** Why does going from 2 modes to 1 not make the reduced solve faster?

<details><summary>Answer</summary>

Solving a 1 × 1 or a 2 × 2 system costs almost nothing. The time goes into the 5400 elements, which are all visited in both cases.
</details>

---

**Further reading:** K.-J. Bathe, *Finite Element Procedures*, ch. 4 (linear) and ch. 6 (nonlinear). In this package: [`docs/01`](../docs/01_continuum_mechanics_and_materials.md) for materials, [`docs/02`](../docs/02_solid_continua_linear_tet4.md) for tetrahedra, [`docs/06`](../docs/06_solvers_and_analysis_pipelines.md) for solvers.
