(* Render high-resolution 3D Mathematica figures for BSA (4F5S) protein, meshes, and 6 dimer poses *)
(* Uses explicit Wolfram Unicode escapes (\:010d=č, \:0161=š, \:017e=ž, \[Angstrom], \[Degree]) for crisp UTF-8! *)

expDir = FileNameJoin[{"INPUT", "protein_meshes_4F5S", "wl_export"}];
imgDir = FileNameJoin[{"..", "Razumevanje", "Images"}];
If[!DirectoryQ[imgDir], CreateDirectory[imgDir]];

Print["Loading exported BSA atoms, meshes, and poses..."];
atoms = Import[FileNameJoin[{expDir, "bsa_atoms.csv"}], "CSV"];
vIso = Import[FileNameJoin[{expDir, "ses_isotropic_4500_v.csv"}], "CSV"];
fIso = Round[Import[FileNameJoin[{expDir, "ses_isotropic_4500_f.csv"}], "CSV"]];
vWin = Import[FileNameJoin[{expDir, "ses_qem_flip_vol_4500_v.csv"}], "CSV"];
fWin = Round[Import[FileNameJoin[{expDir, "ses_qem_flip_vol_4500_f.csv"}], "CSV"]];
vRef = Import[FileNameJoin[{expDir, "ref_unbiased_qem_14000_v.csv"}], "CSV"];
fRef = Round[Import[FileNameJoin[{expDir, "ref_unbiased_qem_14000_f.csv"}], "CSV"]];
poses = Import[FileNameJoin[{expDir, "poses.csv"}], "CSV"];

vpMonomer = {1.35, -2.35, 1.15};
vvMonomer = {0, 0, 1};

(* --- Figure A: 3-panel BSA Atomic Model + Isotropic vs Winning Mesh --- *)
Print["Rendering Figure A: BSA 4F5S atomic model and 3D mesh comparison..."];
negAtoms = Select[atoms, #[[4]] < -0.15 &];
posAtoms = Select[atoms, #[[4]] > 0.15 &];
neuAtoms = Select[atoms, Abs[#[[4]]] <= 0.15 &];

pAtoms = Graphics3D[
	{
		{Specularity[White, 25], RGBColor[0.78, 0.80, 0.84], Ball[neuAtoms[[All, 1 ;; 3]], 0.82 * neuAtoms[[All, 5]]]},
		{Specularity[White, 30], RGBColor[0.85, 0.22, 0.20], Ball[negAtoms[[All, 1 ;; 3]], 0.90 * negAtoms[[All, 5]]]},
		{Specularity[White, 30], RGBColor[0.18, 0.44, 0.84], Ball[posAtoms[[All, 1 ;; 3]], 0.90 * posAtoms[[All, 5]]]},
		GraphicsComplex[
			vRef,
			{Opacity[0.20], RGBColor[0.70, 0.86, 0.96], EdgeForm[None], Polygon[fRef]}
		]
	},
	Boxed -> False,
	Axes -> False,
	Lighting -> "Neutral",
	ViewPoint -> vpMonomer,
	ViewVertical -> vvMonomer,
	ImageSize -> {430, 380},
	PlotLabel -> Style["(a) Atomski model BSA (4F5S) + prosojni SES\n(rde\:010de: q < 0, modro: q > 0)", 11.5, Bold, FontFamily -> "Helvetica", Black]
];

pIso = Graphics3D[
	{
		GraphicsComplex[
			vIso,
			{
				Specularity[White, 16],
				RGBColor[0.92, 0.56, 0.44],
				EdgeForm[{Thickness[0.0010], GrayLevel[0.20], Opacity[0.65]}],
				Polygon[fIso]
			}
		]
	},
	Boxed -> False,
	Axes -> False,
	Lighting -> "Neutral",
	ViewPoint -> vpMonomer,
	ViewVertical -> vvMonomer,
	ImageSize -> {430, 380},
	PlotLabel -> Style["(b) Izotropna mre\:017ea (N = 4474)\nzgladi izbokline, 124 nabojev zunaj", 11.5, Bold, FontFamily -> "Helvetica", Black]
];

pWin = Graphics3D[
	{
		GraphicsComplex[
			vWin,
			{
				Specularity[White, 16],
				RGBColor[0.42, 0.68, 0.88],
				EdgeForm[{Thickness[0.0010], GrayLevel[0.18], Opacity[0.65]}],
				Polygon[fWin]
			}
		]
	},
	Boxed -> False,
	Axes -> False,
	Lighting -> "Neutral",
	ViewPoint -> vpMonomer,
	ViewVertical -> vvMonomer,
	ImageSize -> {430, 380},
	PlotLabel -> Style["(c) Zvezni SES + QEM + obra\:010danje robov + V\n(N = 4500, dA = 1,3 %, 0 nabojev zunaj)", 11.5, Bold, FontFamily -> "Helvetica", Black]
];

figMeshes = GraphicsRow[{pAtoms, pIso, pWin}, Spacings -> 8, ImageSize -> 1340, Background -> White];
outMeshes = FileNameJoin[{imgDir, "fig_prot_bsa_3d_meshes.png"}];
Export[outMeshes, figMeshes, ImageResolution -> 180];
Print["Saved: ", outMeshes];

(* --- Figure B: 2x3 Grid of All 6 BSA-BSA Dimer Poses (smooth 14k SES, uniform horizontal framing) --- *)
Print["Rendering Figure B: 6 BSA-BSA dimer poses in 3D..."];
poseTitles = {
	"Lega 1: blizu (3,5 \[Angstrom]), os x",
	"Lega 2: blizu (3,5 \[Angstrom]), os y, rot. 90\[Degree]",
	"Lega 3: blizu (3,5 \[Angstrom]), os z, rot. 160\[Degree]",
	"Lega 4: srednje (7,5 \[Angstrom]), os x, rot. 90\[Degree]",
	"Lega 5: srednje (7,5 \[Angstrom]), diag., rot. 120\[Degree]",
	"Lega 6: dale\:010d (14,0 \[Angstrom]), os y, rot. 70\[Degree]"
};

(* Choose ViewPoint + ViewVertical so EVERY dimer aligns neatly horizontally in its panel! *)
poseViews = {
	{{0.35, -2.8, 0.95},  {0, 0, 1}},
	{{2.8, -0.35, 0.95},  {0, 0, 1}},
	{{2.6, -1.2, 0.25},   {0, 1, 0}},
	{{0.35, -2.8, 0.95},  {0, 0, 1}},
	{{1.6, -2.2, 1.3},    {-1, -1, 2}},
	{{2.8, -0.35, 0.95},  {0, 0, 1}}
};

(* Precompute smooth vertex normals on 14k reference mesh for silky Phong molecular surface shading *)
ComputeVertexNormals[verts_, faces_] := Module[{nV = Length[verts], vn, p0, p1, p2, fn},
	vn = ConstantArray[{0.0, 0.0, 0.0}, nV];
	Do[
		p0 = verts[[f[[1]]]]; p1 = verts[[f[[2]]]]; p2 = verts[[f[[3]]]];
		fn = Cross[p1 - p0, p2 - p0];
		vn[[f[[1]]]] += fn; vn[[f[[2]]]] += fn; vn[[f[[3]]]] += fn;,
		{f, faces}
	];
	Map[If[Norm[#] > 10^-12, # / Norm[#], {0.0, 0.0, 1.0}] &, vn]
];

vnRef = ComputeVertexNormals[vRef, fRef];

dimerPanels = Table[
	Module[{row, rot, tr, cdist, vB, vnB, vp, vv},
		row = poses[[k]];
		rot = Partition[row[[1 ;; 9]], 3];
		tr = row[[10 ;; 12]];
		cdist = row[[14]];
		vB = Map[(rot . # + tr) &, vRef];
		vnB = Map[(rot . #) &, vnRef];
		{vp, vv} = poseViews[[k]];
		Graphics3D[
			{
				GraphicsComplex[
					vRef,
					{Specularity[White, 25], RGBColor[0.34, 0.62, 0.85], EdgeForm[None], Polygon[fRef]},
					VertexNormals -> vnRef
				],
				GraphicsComplex[
					vB,
					{Specularity[White, 25], RGBColor[0.90, 0.48, 0.34], EdgeForm[None], Polygon[fRef]},
					VertexNormals -> vnB
				]
			},
			Boxed -> False,
			Axes -> False,
			Lighting -> "Neutral",
			ViewPoint -> vp,
			ViewVertical -> vv,
			SphericalRegion -> False,
			PlotRangePadding -> Scaled[0.03],
			ImageSize -> {420, 300},
			PlotLabel -> Style[
				poseTitles[[k]] <> "\n(d_cm = " <> ToString[NumberForm[cdist, {4, 1}]] <> " \[Angstrom])",
				11.0, Bold, FontFamily -> "Helvetica", Black
			]
		]
	],
	{k, 1, Length[poses]}
];

figPoses = GraphicsGrid[Partition[dimerPanels, 3], Spacings -> {8, 10}, ImageSize -> 1320, Background -> White];
outPoses = FileNameJoin[{imgDir, "fig_prot_dimer_poses_3d.png"}];
Export[outPoses, figPoses, ImageResolution -> 180];
Print["Saved: ", outPoses];
