(* Render 3D triangulated two-cluster meshes (k=2 and k=4) for BEM vs MultiSphere report *)
$HistoryLength = 0;

dataDir = FileNameJoin[{
	"OUTPUT",
	"GAREY_bemvsms3_2026-12-18_14-56-17_9bd16a8e",
	"bem_vs_multisphere_two_3sphere_clusters_2026-12-18_14-56-29"
}];
jsonPath = FileNameJoin[{dataDir, "bem_test_scene.json"}];
imgDir = FileNameJoin[{"..", "Razumevanje", "Images"}];
If[!DirectoryQ[imgDir], CreateDirectory[imgDir]];

data = Import[jsonPath, "RawJSON"];
nA = data["nA"];
pos = N[data["charge_positions"]];
q = N[data["charge_values"]];

renderMesh[meshKey_String, titleStr_String, outName_String] := Module[
	{m, verts, faces, labels, polysA, polysB, charges, gr, outPath, outCopy},

	m = data[meshKey];
	verts = N[m["vertices"]];
	faces = m["faces"] + 1;
	labels = m["labels"];

	polysA = Polygon[verts[[#]]] & /@ Pick[faces, Thread[labels < nA]];
	polysB = Polygon[verts[[#]]] & /@ Pick[faces, Thread[labels >= nA]];

	charges = Table[
		{
			Directive[If[q[[k]] >= 0, RGBColor[0.84, 0.15, 0.16], RGBColor[0.12, 0.32, 0.85]], Specularity[White, 20]],
			Sphere[pos[[k]], 0.28 + 0.18 * Abs[q[[k]]]]
		},
		{k, Length[q]}
	];

	gr = Graphics3D[
		{
			{Directive[RGBColor[0.24, 0.52, 0.78], Opacity[0.34], EdgeForm[Directive[RGBColor[0.12, 0.30, 0.52], Opacity[0.55], Thickness[0.0018]]]], polysA},
			{Directive[RGBColor[0.20, 0.66, 0.45], Opacity[0.34], EdgeForm[Directive[RGBColor[0.10, 0.42, 0.28], Opacity[0.55], Thickness[0.0018]]]], polysB},
			charges
		},
		Boxed -> True,
		BoxStyle -> Directive[GrayLevel[0.6], Thin],
		Axes -> True,
		AxesLabel -> {Style["x [\[Angstrom]]", 11, FontFamily -> "Helvetica"],
			Style["y [\[Angstrom]]", 11, FontFamily -> "Helvetica"],
			Style["z [\[Angstrom]]", 11, FontFamily -> "Helvetica"]},
		TicksStyle -> Directive[9, FontFamily -> "Helvetica", GrayLevel[0.25]],
		Lighting -> "Neutral",
		ViewPoint -> {0.15, -2.7, 1.15},
		ViewVertical -> {0, 0, 1},
		PlotRange -> All,
		PlotRangePadding -> Scaled[0.04],
		Background -> White,
		ImageSize -> 520,
		PlotLabel -> Style[titleStr, 12, Bold, FontFamily -> "Helvetica", Black]
	];

	outPath = FileNameJoin[{imgDir, outName}];
	outCopy = FileNameJoin[{dataDir, outName}];
	Export[outPath, gr, ImageResolution -> 240];
	Export[outCopy, gr, ImageResolution -> 240];
	Print["Exported: ", outPath];
];

renderMesh["mesh_k2", "Geodetska triangulacija k = 2 (80 trikotnikov/kroglo, skupaj 480)", "fig_bem_mesh_k2.png"];
renderMesh["mesh_k4", "Geodetska triangulacija k = 4 (320 trikotnikov/kroglo, skupaj 1920)", "fig_bem_mesh_k4.png"];
