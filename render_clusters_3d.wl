(* Render 3D visualizations of the representative two-cluster pair at short, medium, and long gaps *)
$HistoryLength = 0;

dataDir = FileNameJoin[{
	"OUTPUT",
	"GAREY_pconv2_2026-12-18_14-02-32_689878e1",
	"p_convergence_two_clusters_2026-12-18_14-02-38"
}];
jsonPath = FileNameJoin[{dataDir, "representative_clusters.json"}];
imgDir = FileNameJoin[{"..", "Razumevanje", "Images"}];
If[!DirectoryQ[imgDir], CreateDirectory[imgDir]];

data = Import[jsonPath, "RawJSON"];
cA = N[data["cA"]];
rA = N[data["rA"]];
posA = N[data["posA"]];
qA = N[data["qA"]];
cB0 = N[data["cB"]];
rB = N[data["rB"]];
posB0 = N[data["posB"]];
qB = N[data["qB"]];
shifts = data["shifts_x_by_gap"];

renderClusterGap[gapKey_String, titleStr_String, imgWidth_] := Module[
	{dx, gapVal, cB, posB, spheresA, spheresB, chargesA, chargesB,
	 bestPair, bestGap, i, j, d, g, p1, p2, dir, gapLine, gr, outPath, outPathCopy},

	dx = N[shifts[gapKey]["dx_A"]];
	gapVal = N[shifts[gapKey]["gap_A"]];
	cB = (# + {dx, 0.0, 0.0}) & /@ cB0;
	posB = (# + {dx, 0.0, 0.0}) & /@ posB0;

	(* Find closest pair of spheres between A and B to draw the exact surface-to-surface gap *)
	bestGap = Infinity;
	bestPair = {1, 1};
	For[i = 1, i <= Length[cA], i++,
		For[j = 1, j <= Length[cB], j++,
			d = Norm[cB[[j]] - cA[[i]]];
			g = d - (rA[[i]] + rB[[j]]);
			If[g < bestGap, bestGap = g; bestPair = {i, j}];
		];
	];
	{i, j} = bestPair;
	dir = Normalize[cB[[j]] - cA[[i]]];
	p1 = cA[[i]] + rA[[i]] * dir;
	p2 = cB[[j]] - rB[[j]] * dir;

	spheresA = Table[
		{Directive[RGBColor[0.24, 0.52, 0.78], Opacity[0.26], Specularity[White, 35]], Sphere[cA[[k]], rA[[k]]]},
		{k, Length[cA]}
	];
	spheresB = Table[
		{Directive[RGBColor[0.20, 0.66, 0.45], Opacity[0.26], Specularity[White, 35]], Sphere[cB[[k]], rB[[k]]]},
		{k, Length[cB]}
	];
	chargesA = Table[
		{
			Directive[If[qA[[k]] >= 0, RGBColor[0.84, 0.15, 0.16], RGBColor[0.12, 0.32, 0.85]], Specularity[White, 20]],
			Sphere[posA[[k]], 0.28 + 0.22 * Abs[qA[[k]]]]
		},
		{k, Length[qA]}
	];
	chargesB = Table[
		{
			Directive[If[qB[[k]] >= 0, RGBColor[0.84, 0.15, 0.16], RGBColor[0.12, 0.32, 0.85]], Specularity[White, 20]],
			Sphere[posB[[k]], 0.28 + 0.22 * Abs[qB[[k]]]]
		},
		{k, Length[qB]}
	];
	gapLine = {
		Directive[RGBColor[0.15, 0.15, 0.15], Thickness[0.006], Dashed],
		Line[{p1, p2}],
		Directive[RGBColor[0.15, 0.15, 0.15]],
		Sphere[p1, 0.22], Sphere[p2, 0.22]
	};

	gr = Graphics3D[
		{spheresA, spheresB, chargesA, chargesB, gapLine},
		Boxed -> True,
		BoxStyle -> Directive[GrayLevel[0.6], Thin],
		Axes -> True,
		AxesLabel -> {Style["x [\[Angstrom]]", 11, FontFamily -> "Helvetica"],
			Style["y [\[Angstrom]]", 11, FontFamily -> "Helvetica"],
			Style["z [\[Angstrom]]", 11, FontFamily -> "Helvetica"]},
		TicksStyle -> Directive[9, FontFamily -> "Helvetica", GrayLevel[0.25]],
		Lighting -> "Neutral",
		ViewPoint -> {0.15, -2.8, 1.15},
		ViewVertical -> {0, 0, 1},
		PlotRange -> All,
		PlotRangePadding -> Scaled[0.04],
		Background -> White,
		ImageSize -> imgWidth,
		PlotLabel -> Style[titleStr, 12, Bold, FontFamily -> "Helvetica", Black]
	];

	outPath = FileNameJoin[{imgDir, "fig_cluster_3d_" <> gapKey <> ".png"}];
	outPathCopy = FileNameJoin[{dataDir, "fig_cluster_3d_" <> gapKey <> ".png"}];
	Export[outPath, gr, ImageResolution -> 240];
	Export[outPathCopy, gr, ImageResolution -> 240];
	Print["Exported: ", outPath, " (min gap = ", NumberForm[bestGap, {4, 2}], " A)"];
];

renderClusterGap["short", "Kratka razdalja: g = 1.0 \[Angstrom]", 480];
renderClusterGap["medium", "Srednja razdalja: g = 8.0 \[Angstrom]", 520];
renderClusterGap["long", "Velika razdalja: g = 24.0 \[Angstrom]", 620];
