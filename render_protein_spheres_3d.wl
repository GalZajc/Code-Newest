(* Render high-resolution 3D Mathematica comparison of BSA (4F5S) dielectric-sphere packings *)
(* Uses explicit Wolfram Unicode escapes (\:010d=č, \:0161=š, \:017e=ž) for crisp Slovenian labels! *)

expDir = FileNameJoin[{"INPUT", "protein_spheres_4F5S", "wl_export"}];
imgDir = FileNameJoin[{"..", "Razumevanje", "Images"}];
If[!DirectoryQ[imgDir], CreateDirectory[imgDir]];

vEnv = Import[FileNameJoin[{expDir, "bsa_env_v.csv"}], "CSV"];
fEnv = Round[Import[FileNameJoin[{expDir, "bsa_env_f.csv"}], "CSV"]];

vp = {1.35, -2.35, 1.15};
vv = {0, 0, 1};

RenderSpherePanel[csvName_, title_, baseColor_] := Module[{sph, cols},
	sph = Import[FileNameJoin[{expDir, csvName}], "CSV"];
	If[VectorQ[sph], sph = {sph}];
	Graphics3D[
		{
			{
				Specularity[White, 28],
				Table[
					{Blend[{baseColor, RGBColor[0.95, 0.88, 0.65]}, 0.35 * (i - 1) / Max[Length[sph] - 1, 1]],
					 Sphere[sph[[i, 1 ;; 3]], sph[[i, 4]]]},
					{i, 1, Length[sph]}
				]
			},
			GraphicsComplex[
				vEnv,
				{Opacity[0.22], RGBColor[0.55, 0.72, 0.88], EdgeForm[None], Polygon[fEnv]}
			]
		},
		Boxed -> False,
		Axes -> False,
		Lighting -> "Neutral",
		ViewPoint -> vp,
		ViewVertical -> vv,
		ImageSize -> {420, 340},
		PlotLabel -> Style[title, 11.5, Bold, FontFamily -> "Helvetica", Black]
	]
];

pG6  = RenderSpherePanel["greedy_inscribed_K06.csv", "Po\:017ere\:0161no v\:010drtane (K = 6)\n14 % volumna, 13 % nabojev", RGBColor[0.82, 0.34, 0.28]];
pG20 = RenderSpherePanel["greedy_inscribed_K20.csv", "Po\:017ere\:0161no v\:010drtane (K = 20)\n24 % volumna, 22 % nabojev", RGBColor[0.82, 0.34, 0.28]];
pG50 = RenderSpherePanel["greedy_inscribed_K50.csv", "Po\:017ere\:0161no v\:010drtane (K = 50)\n32 % volumna, 32 % nabojev", RGBColor[0.82, 0.34, 0.28]];

pP6  = RenderSpherePanel["protruding_volume_fit_K06.csv", "Volumensko prileganje (K = 6)\n72 % volumna, IoU = 0,50, 54 % q", RGBColor[0.18, 0.56, 0.78]];
pP20 = RenderSpherePanel["protruding_volume_fit_K20.csv", "Volumensko prileganje (K = 20)\n60 % volumna, IoU = 0,49, 50 % q", RGBColor[0.18, 0.56, 0.78]];
pP50 = RenderSpherePanel["protruding_volume_fit_K50.csv", "Volumensko prileganje (K = 50)\n64 % volumna, IoU = 0,54, 58 % q", RGBColor[0.18, 0.56, 0.78]];

fig = GraphicsGrid[{{pG6, pG20, pG50}, {pP6, pP20, pP50}}, Spacings -> {8, 10}, ImageSize -> 1320, Background -> White];
outPath = FileNameJoin[{imgDir, "fig_prot_spheres_3d.png"}];
Export[outPath, fig, ImageResolution -> 180];
Print["Saved: ", outPath];
