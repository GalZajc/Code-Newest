(* Render 3D visualization of the Test 2 configuration: single centered charge per sphere *)
$HistoryLength = 0;

dataDir = FileNameJoin[{
	"OUTPUT",
	"GAREY_pconv2_2026-12-18_14-02-32_689878e1",
	"p_convergence_two_clusters_2026-12-18_14-02-38"
}];
jsonPath = FileNameJoin[{dataDir, "representative_clusters.json"}];
imgDir = FileNameJoin[{"..", "Razumevanje", "Images"}];

data = Import[jsonPath, "RawJSON"];
cA = N[data["cA"]];
rA = N[data["rA"]];
posA = N[data["posA"]];
qA = N[data["qA"]];
dx = N[data["shifts_x_by_gap"]["short"]["dx_A"]];
cB = (# + {dx, 0.0, 0.0}) & /@ N[data["cB"]];
rB = N[data["rB"]];
posB = (# + {dx, 0.0, 0.0}) & /@ N[data["posB"]];
qB = N[data["qB"]];

(* Compute net centered charge per sphere matching run_limiting_tests.py *)
netCharge[centers_, radii_, pos_, q_] := Table[
	Total[Pick[q, Thread[Map[Norm[# - centers[[j]]] &, pos] < radii[[j]]]]],
	{j, Length[centers]}
];
qCentA = netCharge[cA, rA, posA, qA];
qCentB = netCharge[cB, rB, posB, qB];

(* Closest pair gap line *)
bestGap = Infinity;
bestPair = {1, 1};
For[i = 1, i <= Length[cA], i++,
	For[j = 1, j <= Length[cB], j++,
		g = Norm[cB[[j]] - cA[[i]]] - (rA[[i]] + rB[[j]]);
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
		Directive[If[qCentA[[k]] >= 0, RGBColor[0.84, 0.15, 0.16], RGBColor[0.12, 0.32, 0.85]], Specularity[White, 20]],
		Sphere[cA[[k]], 0.32 + 0.14 * Abs[qCentA[[k]]]]
	},
	{k, Length[cA]}
];
chargesB = Table[
	{
		Directive[If[qCentB[[k]] >= 0, RGBColor[0.84, 0.15, 0.16], RGBColor[0.12, 0.32, 0.85]], Specularity[White, 20]],
		Sphere[cB[[k]], 0.32 + 0.14 * Abs[qCentB[[k]]]]
	},
	{k, Length[cB]}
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
	ImageSize -> 480,
	PlotLabel -> Style["Test 2: en naboj v sredi\[SHacek]\[CHacek]u vsake krogle (\[Alpha] = 1.0)", 12, Bold, FontFamily -> "Helvetica", Black]
];

outPath = FileNameJoin[{imgDir, "fig_cluster_3d_test2_centered.png"}];
Export[outPath, gr, ImageResolution -> 240];
Print["Exported: ", outPath];
