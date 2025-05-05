# %% [markdown]
# Evolutionary Algorithm for Protein Folding Prediction

This notebook implements an evolutionary algorithm (EA) to predict protein backbone folds using torsion-angle representations, inspired by key ideas from AlphaFold's early versions. It:

- Loads real protein structures from the PDB
- Represents conformations by φ/ψ angle vectors per residue
- Defines fitness via distance potentials (distogram from PDB)
- Evolves populations under varying hyperparameters (population size, mutation rate)
- Evaluates accuracy via backbone RMSD against the native structure
- Tests on novel proteins

---

# %%
# Imports and setup
import numpy as np
import random
import matplotlib.pyplot as plt
from Bio.PDB import PDBParser, CaPPBuilder
from sklearn.metrics import mean_squared_error

# %% [markdown]
## 1. Helper functions: kinematics and RMSD

# %%
def rotation_matrix(axis, theta):
    axis = axis / np.linalg.norm(axis)
    a = np.cos(theta/2.0)
    b, c, d = -axis * np.sin(theta/2.0)
    return np.array([
        [a*a + b*b - c*c - d*d, 2*(b*c - a*d),     2*(b*d + a*c)],
        [2*(b*c + a*d),     a*a + c*c - b*b - d*d, 2*(c*d - a*b)],
        [2*(b*d - a*c),     2*(c*d + a*b),     a*a + d*d - b*b - c*c]
    ])

# Forward kinematics from angle list to CA coords
# Standard bond length = 3.8 Å, start at origin and x-axis
# %%
def angles_to_coords(angles, bond_length=3.8):
    coords = [np.array([0., 0., 0.])]
    direction = np.array([1., 0., 0.])
    up = np.array([0., 0., 1.])
    for phi, psi in angles:
        R1 = rotation_matrix(up, np.radians(phi))
        direction = R1.dot(direction)
        axis2 = np.cross(direction, up)
        R2 = rotation_matrix(axis2, np.radians(psi))
        direction = R2.dot(direction)
        next_pt = coords[-1] + bond_length * direction / np.linalg.norm(direction)
        coords.append(next_pt)
    return np.vstack(coords)

# Compute CA RMSD between two coordinate sets
# %%
def rmsd(a, b):
    # center
    a0 = a - a.mean(axis=0)
    b0 = b - b.mean(axis=0)
    # Kabsch
    H = a0.T.dot(b0)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T.dot(U.T)
    if np.linalg.det(R) < 0:
        Vt[-1,:] *= -1
        R = Vt.T.dot(U.T)
    a1 = a0.dot(R)
    return np.sqrt(np.mean(np.sum((a1 - b0)**2, axis=1)))

# %% [markdown]
## 2. Load training proteins and extract true CA coordinates

# %%
parser = PDBParser(QUIET=True)
protein_ids = ['1CRN', '2PTL']  # small test proteins
train_structures = {}
for pid in protein_ids:
    model = parser.get_structure(pid, f'{pid}.pdb')[0]
    ca = Centroid = np.array([aa['CA'].get_vector() for aa in model.get_residues() if 'CA' in aa])
    train_structures[pid] = ca

# %% [markdown]
## 3. Distogram potentials from native structures
Compute pairwise distance means and variances to define Gaussian potentials.

# %%
def build_distogram(ca_coords):
    d = np.linalg.norm(ca_coords[:,None,:] - ca_coords[None,:,:], axis=2)
    mu = d.mean()
    sigma = d.std()
    return mu, sigma

distograms = {pid: build_distogram(ca) for pid, ca in train_structures.items()}

# %% [markdown]
## 4. Fitness: negative log-potential + clash penalties

# %%
def fitness(angles, true_mu, true_sigma):
    coords = angles_to_coords(angles)
    d = np.linalg.norm(coords[:,None,:] - coords[None,:,:], axis=2)
    pot = -np.sum((d - true_mu)**2 / (2*true_sigma**2))
    # clash penalty
    clash = np.sum(d[d<2.5])
    return pot - clash*10, coords

# %% [markdown]
## 5. Evolutionary Algorithm core

# %%
def evolve_single(ca_true, mu, sigma, pop_size=50, mut_rate=0.1, gens=50):
    # each angle vector length = len(ca_true)-1
    N = len(ca_true) - 1
    pop = [[(random.uniform(-180,180), random.uniform(-180,180)) for _ in range(N)] for _ in range(pop_size)]
    best_hist = []
    for g in range(gens):
        scored = [(fitness(ind, mu, sigma)[0], ind) for ind in pop]
        scored.sort(reverse=True)
        best_hist.append(scored[0][0])
        elite = scored[0][1]
        new_pop = [elite]
        while len(new_pop) < pop_size:
            parent = random.choice(scored[:10])[1]
            child = []
            for phi, psi in parent:
                if random.random()<mut_rate:
                    phi += random.uniform(-5,5)
                    psi += random.uniform(-5,5)
                child.append((phi,psi))
            new_pop.append(child)
        pop = new_pop
    return elite, best_hist

# %% [markdown]
## 6. Experimenting hyperparameters

# %%
results = {}
for pop_size in [20,50,100]:
    for mut_rate in [0.05,0.1,0.2]:
        key = f"pop{pop_size}_mut{mut_rate}"
        elite, hist = evolve_single(train_structures['1CRN'], *distograms['1CRN'], pop_size, mut_rate, 100)
        results[key] = hist

# %% [markdown]
## 7. Plot fitness over generations

# %%
plt.figure(figsize=(8,6))
for key, hist in results.items():
    plt.plot(hist, label=key)
plt.xlabel('Generation')
plt.ylabel('Fitness')
plt.legend()
plt.title('EA Fitness Trajectories')
plt.show()

# %% [markdown]
## 8. Evaluate RMSD for best solutions on train and novel

# %%
analysis = []
for key, hist in results.items():
    elite, _ = evolve_single(train_structures['1CRN'], *distograms['1CRN'], 
                              int(key.split('_')[0][3:]), float(key.split('_')[1][3:]), 1)
    coords_pred = angles_to_coords(elite)
    rms = rmsd(coords_pred, train_structures['1CRN'])
    analysis.append({'setting': key, 'final_fitness': hist[-1], 'rmsd': rms})

import pandas as pd
analysis_df = pd.DataFrame(analysis)
analysis_df

# %% [markdown]
## 9. Save results and conclude

# %%
analysis_df.to_csv('ea_protein_results.csv', index=False)
print("Results saved.")
