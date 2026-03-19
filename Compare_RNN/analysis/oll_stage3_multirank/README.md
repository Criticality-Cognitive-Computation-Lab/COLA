# Stage 3: Multi-rank & decoupling sweeps

Main script:

```
python Compare_RNN\analysis\oll_stage3_multirank\multirank_phase_sweep.py
```

Key scenarios:
- `low_rank`: low-rank recurrent + aligned feedback
- `iid_lowdim_error`: full-rank recurrent + low-dim feedback subspace
- `iid_krylov_error` / `iid_svd_error` / `iid_eig_error`: structured feedback subspaces

Outputs:
- `results.json`
- `*_phase_K{Kmax}.pdf/.png`
- `*_boundary_rho.pdf/.png`, `*_boundary_kappa.pdf/.png`
- `*_best_cos_vs_K.pdf/.png`
