(* Render 3D integrand G0(x0, y) = 1/(4 pi |x0 - y|) over a WATERTIGHT ("sklenjena")
   10-triangle bowl-curved 3D mesh (1 bottom horizontal tri + 3 edge-sharing +
   6 vertex-sharing = 5 triangles around each inner vertex) for 3 points x0 on tau0:
   (a) center, (b) shared edge, (c) shared vertex.
   Tall plot boxes and large uniform upward translation guarantee ZERO perspective overlap. *)

SetOptions[$Output, CharacterEncoding -> "UTF-8"];

(* Slightly irregular horizontal bottom triangle tau0 in z = 0 *)
v0 = {-0.50, -0.33, 0.0};
v1 = { 0.54, -0.25, 0.0};
v2 = {-0.04,  0.56, 0.0};
tau0 = {v0, v1, v2};

(* Slightly wider, more open watertight 3D bowl so inner edges/vertices are never occluded *)
bowlPt[x_, y_] := Module[{r2 = x*x + y*y, z},
	z = 0.32 * Max[0.0, r2 - 0.34];
	{x, y, z}
];

w2 = bowlPt[ 0.08, -1.24];
c1 = bowlPt[ 1.18, -0.70];
w0 = bowlPt[ 1.12,  0.60];
c2 = bowlPt[-0.08,  1.36];
w1 = bowlPt[-1.16,  0.52];
c0 = bowlPt[-1.18, -0.74];

(* 3 edge-sharing neighbors (~30 deg upward tilt) *)
edgeTris = {
	{v1, v0, w2},
	{v2, v1, w0},
	{v0, v2, w1}
};

(* 6 vertex-sharing neighbors (2 per corner, ~47 deg upward tilt) -> 100% watertight bowl! *)
vertTris = {
	{v0, w1, c0},
	{v0, c0, w2},
	{v1, w2, c1},
	{v1, c1, w0},
	{v2, w0, c2},
	{v2, c2, w1}
};

allTris = Join[{tau0}, edgeTris, vertTris];
rimPts = {w2, c1, w0, c2, w1, c0};

(* Three observation points x0 on tau0 *)
xCenter = (v0 + v1 + v2) / 3.0;
xEdge = 0.5 * (v0 + v1);
xVert = v0;

(* Tall box & large uniform upward shift so floating surface NEVER visually overlaps the bowl *)
fCap = 1.60;
zOffset = 2.55;
zPlotMax = zOffset + fCap + 0.06;

(* True-proportion visual scale for the watertight 3D bowl at the bottom *)
zMeshScale = 1.00;
scaleBowlPt[p_] := {p[[1]], p[[2]], zMeshScale * p[[3]]};

(* Fine uniform barycentric subdivision per triangle (nSub = 44 => 1936 sub-tris per tri) *)
nSub = 44;

baryList = {};
Clear[tIdx];
cnt = 0;
Do[
	Do[
		cnt++;
		tIdx[i, j] = cnt;
		k = nSub - i - j;
		AppendTo[baryList, {i, j, k} / N[nSub]];
		, {j, 0, nSub - i}
	],
	{i, 0, nSub}
];

triFaces = {};
Do[
	Do[
		AppendTo[triFaces, {tIdx[i, j], tIdx[i + 1, j], tIdx[i, j + 1]}];
		If[i + j <= nSub - 2,
			AppendTo[triFaces, {tIdx[i + 1, j], tIdx[i + 1, j + 1], tIdx[i, j + 1]}]
		];
		, {j, 0, nSub - 1 - i}
	],
	{i, 0, nSub - 1}
];

intColor[val_] := Module[{t = Clip[val / fCap, {0.0, 1.0}]},
	Blend[
		{
			{0.00, RGBColor[0.09, 0.13, 0.36]},
			{0.12, RGBColor[0.12, 0.38, 0.62]},
			{0.28, RGBColor[0.16, 0.68, 0.56]},
			{0.52, RGBColor[0.92, 0.80, 0.18]},
			{0.78, RGBColor[0.90, 0.30, 0.12]},
			{1.00, RGBColor[0.98, 0.92, 0.82]}
		},
		t
	]
];

(* Subtle vertical drop-lines from the 6 lifted rim vertices to z = 0 *)
dropLinesGfx = {
	Dashed, Thickness[0.0016], GrayLevel[0.58], Opacity[0.62],
	Table[Line[{{p[[1]], p[[2]], 0.0}, scaleBowlPt[p]}], {p, rimPts}]
};
rimShadowGfx = {
	Dotted, Thickness[0.0016], GrayLevel[0.68],
	Line[{#[[1]], #[[2]], 0.0} & /@ Append[rimPts, First[rimPts]]]
};

makeIntegrandPanel[titleStr_, subStr_, x0_] := Module[
	{bowlComplexes, surfComplexes, bowlOutlines, surfOutlines, x0Bowl, x0Top,
	 triPtsTrue, dists, fVals, fPlot, cols, bowlPts, surfPts, bEdgeIdx, m, pA, pB, pC},

	bowlComplexes = {};
	surfComplexes = {};
	bowlOutlines = {};
	surfOutlines = {};

	bEdgeIdx = Join[
		Table[tIdx[nSub - t, t], {t, 0, nSub}],
		Rest[Table[tIdx[0, nSub - t], {t, 0, nSub}]],
		Rest[Table[tIdx[t, 0], {t, 0, nSub}]]
	];

	Do[
		{pA, pB, pC} = allTris[[m]];
		triPtsTrue = Map[#[[1]] * pA + #[[2]] * pB + #[[3]] * pC &, baryList];
		dists = Map[Norm[# - x0] &, triPtsTrue];
		fVals = Map[1.0 / (4.0 * Pi * Max[#, 1.0*^-6]) &, dists];
		fPlot = Map[Min[#, fCap] &, fVals];
		cols = intColor /@ fPlot;

		(* Watertight colored 3D bowl at bottom *)
		bowlPts = scaleBowlPt /@ triPtsTrue;
		AppendTo[bowlComplexes,
			GraphicsComplex[
				bowlPts,
				{Opacity[0.96], EdgeForm[None], Polygon[triFaces]},
				VertexColors -> cols
			]
		];

		(* Continuous, mesh-free, slightly translucent 3D integrand surface translated high above *)
		surfPts = MapThread[{#1[[1]], #1[[2]], zOffset + #2} &, {triPtsTrue, fPlot}];
		AppendTo[surfComplexes,
			GraphicsComplex[
				surfPts,
				{Opacity[0.84], EdgeForm[None], Polygon[triFaces]},
				VertexColors -> cols
			]
		];

		(* Crisp triangle borders on the bowl *)
		AppendTo[bowlOutlines,
			{
				If[m == 1, Thickness[0.0048], Thickness[0.0022]],
				If[m == 1, GrayLevel[0.05], GrayLevel[0.22]],
				Line[scaleBowlPt /@ {pA, pB, pC, pA}]
			}
		];

		(* Draw ALL 10 projected triangle edges on the floating 3D integrand surface *)
		AppendTo[surfOutlines,
			{
				If[m == 1, Thickness[0.0036], Thickness[0.0018]],
				If[m == 1, GrayLevel[0.05], GrayLevel[0.18]],
				Opacity[If[m == 1, 0.88, 0.55]],
				Line[surfPts[[bEdgeIdx]]]
			}
		];
		, {m, 1, 10}
	];

	x0Bowl = scaleBowlPt[x0];
	x0Top = {x0[[1]], x0[[2]], zOffset + fCap};

	Labeled[
		Graphics3D[
			{
				rimShadowGfx,
				dropLinesGfx,
				bowlComplexes,
				bowlOutlines,
				{Dashed, Thickness[0.0028], GrayLevel[0.18], Line[{x0Bowl, x0Top}]},
				{Black, PointSize[0.025], Point[x0Bowl]},
				{White, PointSize[0.014], Point[x0Bowl]},
				surfComplexes,
				surfOutlines
			},
			PlotRange -> {{-1.42, 1.42}, {-1.40, 1.50}, {0.0, zPlotMax}},
			BoxRatios -> {1.0, 1.03, 1.92},
			ViewPoint -> {1.05, -2.15, 2.05},
			ViewVertical -> {0, 0, 1},
			Axes -> {True, True, True},
			AxesEdge -> {{-1, -1}, {1, -1}, {-1, -1}},
			AxesLabel -> {
				Style["x / a", 11, FontFamily -> "Helvetica"],
				Style["y / a", 11, FontFamily -> "Helvetica"],
				Style["1/(4\[Pi]r)", 11, FontFamily -> "Helvetica"]
			},
			Ticks -> {
				{-1, 0, 1},
				{-1, 0, 1},
				{
					{zOffset, "0"},
					{zOffset + 0.4, "0,4"},
					{zOffset + 0.8, "0,8"},
					{zOffset + 1.2, "1,2"},
					{zOffset + 1.6, "\[GreaterEqual]1,6"}
				}
			},
			TicksStyle -> Directive[FontFamily -> "Helvetica", 9.0, GrayLevel[0.2]],
			BoxStyle -> Directive[GrayLevel[0.72], Thin],
			Lighting -> {{"Ambient", White}},
			Background -> White,
			ImageSize -> 385,
			ImagePadding -> {{58, 12}, {18, 6}}
		],
		Column[
			{
				Style[titleStr, 12, Bold, FontFamily -> "Helvetica", GrayLevel[0.12]],
				Style[subStr, 9.5, FontFamily -> "Helvetica", GrayLevel[0.35]]
			},
			Alignment -> Center,
			Spacings -> 0.15
		],
		Top
	]
];

pA = makeIntegrandPanel[
	"(a) To\:010dka x\:2080 v sredini \[Tau]\:2080",
	"1/r \[Rule] \[Infinity] znotraj lastnega trikotnika (i = j)",
	xCenter
];

pB = makeIntegrandPanel[
	"(b) To\:010dka x\:2080 na skupni stranici",
	"1/r \[Rule] \[Infinity] na meji s stranskim sosedom",
	xEdge
];

pC = makeIntegrandPanel[
	"(c) To\:010dka x\:2080 v skupnem ogli\:0161\:010du",
	"1/r \[Rule] \[Infinity] na stiku 5 trikotnikov (tudi 2 ogli\:0161\:010dna soseda)",
	xVert
];

colorBar = BarLegend[
	{intColor, {0.0, fCap}},
	LegendLayout -> "Row",
	LegendMarkerSize -> {380, 14},
	LegendLabel -> Style["Integrand G\:2080(x\:2080, y) = 1 / (4\[Pi] |x\:2080 - y|) na sklenjeni 3D skledi (enak zamik in merilo; vrh odrezan pri 1,6)", 10.5, FontFamily -> "Helvetica", GrayLevel[0.15]],
	LabelStyle -> Directive[FontFamily -> "Helvetica", 9.5, GrayLevel[0.2]],
	Ticks -> {{0.0, "0"}, {0.4, "0,4"}, {0.8, "0,8"}, {1.2, "1,2"}, {1.6, "\[GreaterEqual]1,6 (\[Rule]\[Infinity])"}}
];

fullFig = Column[
	{
		Grid[{{pA, pB, pC}}, Spacings -> {0.4, 0}],
		colorBar
	},
	Alignment -> Center,
	Spacings -> 0.45
];

Export["../Razumevanje/Images/fig_bem_integrand_3d.png", fullFig, ImageResolution -> 260];
Print["DONE: ../Razumevanje/Images/fig_bem_integrand_3d.png"];
