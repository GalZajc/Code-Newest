(* 3D visualization of BSA with fitted n=10 effective charges for 1-sphere, 5-sphere interior, and 5-sphere + gaps *)
baseDir = "OUTPUT/GAREY_bsa-pmf-10q_2026-12-21_10-19-57_7b1fda96/bsa_residue_bem_vs_fitted_spheres_pmf_2026-12-21_10-20-21/_wl_tmp";
verts = Import[FileNameJoin[{baseDir, "verts.csv"}], "CSV"];
faces = Import[FileNameJoin[{baseDir, "faces.csv"}], "CSV"];
sph1 = Import[FileNameJoin[{baseDir, "sph1.csv"}], "CSV"];
sph5 = Import[FileNameJoin[{baseDir, "sph5.csv"}], "CSV"];

loadCsvSafe[fname_] := Module[{p = FileNameJoin[{baseDir, fname}], raw},
	If[!FileExistsQ[p] || FileByteCount[p] == 0, Return[{}]];
	raw = Import[p, "CSV"];
	If[raw === {} || raw === {{}}, Return[{}]];
	If[VectorQ[raw, NumericQ], {raw}, raw]
];

c1In = loadCsvSafe["1_sphere_10q_in.csv"];
c5In = loadCsvSafe["5_spheres_interior_10q_in.csv"];
c5gIn = loadCsvSafe["5_spheres_with_gaps_10q_in.csv"];
c5gEx = loadCsvSafe["5_spheres_with_gaps_10q_ext.csv"];

meshGfx = {
	EdgeForm[None],
	Specularity[White, 15],
	Opacity[0.16],
	RGBColor[0.55, 0.72, 0.88],
	GraphicsComplex[verts, Polygon[faces]]
};

chargeColor[q_] := If[q >= 0, RGBColor[0.85, 0.16, 0.14], RGBColor[0.10, 0.36, 0.82]];
chargeRad[q_] := 1.15 + 0.32 * Min[Abs[q], 8.0];

makeCharges[rows_, isGap_] := Table[
	With[{pt = rows[[i, 1 ;; 3]], q = rows[[i, 4]]},
		If[isGap,
			{EdgeForm[None], Specularity[White, 40], RGBColor[0.04, 0.68, 0.42], Sphere[pt, chargeRad[q]],
			 Opacity[0.35], chargeColor[q], Sphere[pt, chargeRad[q] + 0.55]},
			{EdgeForm[None], Specularity[White, 40], chargeColor[q], Sphere[pt, chargeRad[q]]}
		]
	],
	{i, Length[rows]}
];

makePanel[sphData_, qIn_, qExt_, titleStr_, sphCol_] := Module[{sphGfx},
	sphGfx = Table[
		{EdgeForm[None], Specularity[White, 20], Opacity[0.24], sphCol, Sphere[sphData[[i, 1 ;; 3]], sphData[[i, 4]]]},
		{i, Length[sphData]}
	];
	Graphics3D[
		{meshGfx, sphGfx, makeCharges[qIn, False], makeCharges[qExt, True]},
		Boxed -> False,
		Axes -> False,
		Lighting -> "Neutral",
		ViewPoint -> {0.3, -2.5, 0.9},
		ViewVertical -> {0, 0, 1},
		SphericalRegion -> True,
		ImageSize -> {380, 340},
		PlotLabel -> Style[titleStr, 12, Bold, FontFamily -> "Helvetica", Black]
	]
];

p1 = makePanel[sph1, c1In, {}, "1 krogla (10 notranjih nabojev)", RGBColor[0.82, 0.32, 0.25]];
p2 = makePanel[sph5, c5In, {}, "5 krogel (10 notranjih nabojev)", RGBColor[0.85, 0.55, 0.12]];
p3 = makePanel[sph5, c5gIn, c5gEx, "5 krogel + re\:017ee (5 notr. + 5 v re\:017eah)", RGBColor[0.10, 0.52, 0.64]];

legendRow = Row[{
	Style["Barve nabojev:   ", 11, Bold, FontFamily -> "Helvetica"],
	Graphics[{RGBColor[0.85, 0.16, 0.14], Disk[]}, ImageSize -> 11], Style[" q > 0 (notr.)     ", 11, FontFamily -> "Helvetica"],
	Graphics[{RGBColor[0.10, 0.36, 0.82], Disk[]}, ImageSize -> 11], Style[" q < 0 (notr.)     ", 11, FontFamily -> "Helvetica"],
	Graphics[{RGBColor[0.04, 0.68, 0.42], Disk[]}, ImageSize -> 11], Style[" naboji v re\:017eah med kroglami (obroba = predznak)", 11, FontFamily -> "Helvetica"]
}];

grid = Column[{GraphicsRow[{p1, p2, p3}, Spacings -> 0], legendRow}, Alignment -> Center, Spacings -> 0.4];
outPath = "../Razumevanje/Images/fig_bsa_10q_3d.png";
Export[outPath, grid, ImageResolution -> 200];
Print["Saved: ", outPath];
