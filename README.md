# Code-Newest: Analitični večkrogelni Debye–Hückelov reševalnik (CPU + GPU + batching)

Čista, modularna in ponovljiva implementacija lineariziranega Poisson–Boltzmannovega (Debye–Hückelovega) modela za $\mathcal{N}$ disjunktnih dielektričnih krogel z notranjimi točkastimi naboji — natančno po analitični izpeljavi iz `izpeljava.tex` in `chat za osvežitev in razumevanje.pdf`.

## Kaj je implementirano

- `src/geometry.py`: podatkovne strukture (`DielectricSphere`, `FixedCharge`), preverjanje disjunktnosti in generatorji testnih 3D skupkov.
- `src/gaunt.py`: realni ortonormirani sferični harmoniki na CPU (NumPy/SciPy) in vektorizirani $O(p)$-launch harmoniki na GPU/CPU (PyTorch `float64` in `float32`), prelivno-varna rekurzija za normalizirani Besselov polinom $\hat{k}_\ell(\kappa r)$ ter natančna redka in normalizirana Gauntova tabela $\hat{G}^\lambda_{\ell m, \ell' m'}$ z $\Theta(p^5)$ neničelnimi elementi (brez preliva v `float32` tudi pri $p \ge 12$).
- `src/multisphere_dh.py`:
  - `MultiSphereDHSolver`: podpora za `dtype="float64"` in `dtype="float32"`, analitični multipoli $\mathcal{O}(N_q p^2)$, lokalni koeficienti $\tilde{\tau}_\ell, \tilde{\sigma}_\ell$, Gauntova translacijska matrika $\tilde{T}$ (`gaunt_mode="auto" | "sparse" | "dense"` ter opcijski Yukawa cutoff CSR za $\mathcal{O}(\mathcal{N})$), eliminirani sistem $M \times M$ z direktnim LU ali iterativnim GMRES (privzeta toleranca $10^{-10}$ za `float64` oz. $2\cdot 10^{-6}$ za `float32`), direktna interakcijska energija, perturbacijska vezavna energija dveh skupkov (`solve_two_cluster_binding`) ter pospeševalnika fiksne geometrije $K_{\mathrm{eff}}$ ($M \times M$) in $K_{\mathrm{site}}$ ($N_q \times N_q$).
  - `solve_geometry_batch`: vzporedno reševanje $B$ neodvisnih geometrij hkrati na CPU ali CUDA GPU (`float64` ali `float32`), z matrično-prostim batched GMRES (brez $O(k^2)$ Givensove zanke na GPU) in avtomatskim deljenjem na kose pod pomnilniško mejo.
- `src/sphere_mesh.py`: frekvenčna-$k$ geodetska triangulacija krogel ($20k^2$ skoraj enakostraničnih trikotnikov/kroglo) s podporo za `radius_correction="volume" | "area" | "none"` in preverjanjem disjunktnosti.
- `src/bem_dh.py`: popolnoma samostojen, optimiziran Galerkinov P0 BEM reševalnik (`DirectBEMSolver`, CPU + CUDA GPU, `float64` in `float32`) z eksaktnimi Wilton + Van Oosterom–Strackee singularnimi integrali, 3-nivojsko kvadraturo, $2\times 2$ blokovno-predpogojenim GMRES, ekvilibriranim LU in eksaktno perturbacijsko vezavno energijo dveh večkrogelnih skupkov.

## Ukazi (Windows PowerShell)

Lokalni enotski testi:

```powershell
Set-Location -LiteralPath 'C:\Users\galza\Documents\ŠOLA\Fizika\5. letnik\RMD2\Code-Newest'
& 'C:\Users\galza\Documents\ŠOLA\Fizika\5. letnik\RMD2\Code-New\.venv\Scripts\python.exe' -m unittest discover -s tests -v
```

Zagon primerjave in meritev kompleksnosti na GAREY (CPU + RTX 3060):

```powershell
$gareyRunner = Join-Path $env:USERPROFILE '.gemini\config\plugins\migrated-settings\skills\run-on-garey\scripts\garey.ps1'
$credentialFile = Join-Path $env:USERPROFILE '.codex\run-on-garey-local-same-password.xml'
& $gareyRunner -Action Run -ProjectPath 'C:\Users\galza\Documents\ŠOLA\Fizika\5. letnik\RMD2\Code-Newest' -Command 'python run_validation_and_benchmarks.py' -Mode gpu -Experiment cnw -CredentialFile $credentialFile -Wait
```

Zagon testov natančnosti in hitrosti za `float32` ter GPU optimizacije na GAREY:

```powershell
$gareyRunner = Join-Path $env:USERPROFILE '.gemini\config\plugins\migrated-settings\skills\run-on-garey\scripts\garey.ps1'
$credentialFile = Join-Path $env:USERPROFILE '.codex\run-on-garey-local-same-password.xml'
& $gareyRunner -Action Run -ProjectPath 'C:\Users\galza\Documents\ŠOLA\Fizika\5. letnik\RMD2\Code-Newest' -Command 'python run_fp32_and_opt_benchmark.py' -Mode gpu -Experiment fp32fin -CredentialFile $credentialFile -Wait
```
