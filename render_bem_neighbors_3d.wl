(* Render high-resolution, mesh-free, slightly translucent 3D potential V(x)
   above a horizontal irregular triangle tau0 at the bottom of a WATERTIGHT
   ("sklenjena") 10-triangle 3D bowl (1 bottom + 3 edge-sharing + 6 vertex-sharing),
   all 3 subplots on the exact same vertical potential scale and shared colormap. *)

SetOptions[$Output, CharacterEncoding -> "UTF-8"];

(* Exact same watertight 10-triangle 3D bowl geometry as render_bem_integrand_3d.wl *)
v0 = {-0.50, -0.33, 0.0};
v1 = { 0.54, -0.25, 0.0};
v2 = {-0.04,  0.56, 0.0};
tau0 = {v0, v1, v2};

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

edgeTris = {
	{v1, v0, w2},
	{v2, v1, w0},
	{v0, v2, w1}
};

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

(* Exact closed-form Wilton (1984) potential V0(x) using TRUE unscaled 3D coordinates *)
wiltonV0[x_, tri_] := Module[
	{p0, p1, p2, nVec, nHat, d, absD, xp, edges, sumI, pm, pp, edgeVec, tHat, mHat,
	 dm, dp, P0, lm, lp, Rm, Rp, num, den, logTerm, R02, beta},
	{p0, p1, p2} = tri;
	nVec = Cross[p1 - p0, p2 - p0];
	nHat = nVec / Norm[nVec];
	d = (x - p0) . nHat;
	absD = Abs[d];
	xp = x - d * nHat;
	edges = {{p0, p1}, {p1, p2}, {p2, p0}};
	sumI = 0.0;
	Do[
		{pm, pp} = edges[[k]];
		edgeVec = pp - pm;
		tHat = edgeVec / Norm[edgeVec];
		mHat = Cross[tHat, nHat];
		dm = pm - xp;
		dp = pp - xp;
		P0 = dm . mHat;
		If[Abs[P0] > 1.0*^-14,
			lm = dm . tHat;
			lp = dp . tHat;
			Rm = Norm[pm - x];
			Rp = Norm[pp - x];
			If[lp + lm >= 0.0,
				num = Rp + lp; den = Rm + lm;,
				num = Rm - lm; den = Rp - lp;
			];
			logTerm = Log[Max[num, 1.0*^-30] / Max[den, 1.0*^-30]];
			R02 = P0*P0 + d*d;
			beta = ArcTan[R02 + absD*Rp, P0*lp] - ArcTan[R02 + absD*Rm, P0*lm];
			sumI += P0 * logTerm - absD * beta;
		],
		{k, 1, 3}
	];
	sumI / (4.0 * Pi)
];

(* High-resolution regular barycentric grid (nSub = 72 => 5184 smooth sub-triangles) *)
nSub = 72;
zObs = 0.002;
vMax = 0.36;

(* True isotropic 1:1:1 visual scale for the watertight 3D bowl inside the V-axis box *)
(* xSpan = 2.64, boxX = 1.0; vMax = 0.30, boxZ = 0.82 => zMeshScale = (1.0/2.64)/(0.82/0.30) *)
zMeshScale = (1.0 / 2.84) / (0.82 / vMax);
scalePt[p_] := {p[[1]], p[[2]], zMeshScale * p[[3]]};
scaleTri[tri_] := scalePt /@ tri;

pts2D = {};
Clear[idxMap];
cnt = 0;
Do[
	Do[
		cnt++;
		idxMap[i, j] = cnt;
		k = nSub - i - j;
		pt = (i * v0 + j * v1 + k * v2) / N[nSub];
		AppendTo[pts2D, {pt[[1]], pt[[2]], zObs}];
		, {j, 0, nSub - i}
	],
	{i, 0, nSub}
];

subFaces = {};
Do[
	Do[
		AppendTo[subFaces, {idxMap[i, j], idxMap[i + 1, j], idxMap[i, j + 1]}];
		If[i + j <= nSub - 2,
			AppendTo[subFaces, {idxMap[i + 1, j], idxMap[i + 1, j + 1], idxMap[i, j + 1]}]
		];
		, {j, 0, nSub - 1 - i}
	],
	{i, 0, nSub - 1}
];

edge01 = Table[idxMap[nSub - t, t], {t, 0, nSub}];
edge12 = Table[idxMap[0, nSub - t], {t, 0, nSub}];
edge20 = Table[idxMap[t, 0], {t, 0, nSub}];
boundaryIdx = Join[edge01, Rest[edge12], Rest[edge20]];

valsSelf = Table[wiltonV0[pt, tau0], {pt, pts2D}];
valsEdge = Table[Sum[wiltonV0[pt, edgeTris[[m]]], {m, 1, 3}], {pt, pts2D}];
valsVert = Table[Sum[wiltonV0[pt, vertTris[[m]]], {m, 1, 6}], {pt, pts2D}];

Print["Self range: ", Min[valsSelf], " .. ", Max[valsSelf]];
Print["Edge range: ", Min[valsEdge], " .. ", Max[valsEdge]];
Print["Vert range: ", Min[valsVert], " .. ", Max[valsVert]];

potColor[v_] := Module[{t = Clip[v / vMax, {0.0, 1.0}]},
	Blend[
		{
			{0.00, RGBColor[0.12, 0.16, 0.42]},
			{0.25, RGBColor[0.13, 0.44, 0.62]},
			{0.50, RGBColor[0.18, 0.70, 0.56]},
			{0.75, RGBColor[0.88, 0.80, 0.22]},
			{1.00, RGBColor[0.86, 0.24, 0.16]}
		},
		t
	]
];

makeSkirt[pts3D_, bIdx_] := Module[{quads, aIdx, bI, pA, pB},
	quads = Table[
		aIdx = bIdx[[m]];
		bI = bIdx[[m + 1]];
		pA = pts3D[[aIdx]];
		pB = pts3D[[bI]];
		Polygon[{{pA[[1]], pA[[2]], 0.0}, {pB[[1]], pB[[2]], 0.0}, pB, pA}],
		{m, 1, Length[bIdx] - 1}
	];
	{Opacity[0.11], RGBColor[0.25, 0.35, 0.50], EdgeForm[None], quads}
];

dropLinesGfx = {
	Dashed, Thickness[0.0018], GrayLevel[0.56], Opacity[0.65],
	Table[Line[{{p[[1]], p[[2]], 0.0}, scalePt[p]}], {p, rimPts}]
};
rimShadowGfx = {
	Dotted, Thickness[0.0016], GrayLevel[0.68],
	Line[{#[[1]], #[[2]], 0.0} & /@ Append[rimPts, First[rimPts]]]
};

fmtNum[x_] := StringReplace[ToString[NumberForm[x, {4, 3}]], "." -> ","];

makePanel[titleStr_, vals_, activeIndices_] := Module[
	{pts3D, vCols, surfGfx, baseGfx, skirtGfx, borderGfx, triCol, edgeCol, isAct,
	 subStr, sTri, nAct},
	pts3D = MapThread[{#1[[1]], #1[[2]], #2} &, {pts2D, vals}];
	vCols = potColor /@ vals;

	surfGfx = GraphicsComplex[
		pts3D,
		{Opacity[0.82], EdgeForm[None], Polygon[subFaces]},
		VertexColors -> vCols
	];

	skirtGfx = makeSkirt[pts3D, boundaryIdx];

	borderGfx = {
		Thickness[0.0038], GrayLevel[0.12], Opacity[0.88],
		Line[pts3D[[boundaryIdx]]]
	};

	(* Watertight 10-triangle 3D bowl with subtle shading so bowl walls look clearly 3D *)
	baseGfx = Table[
		isAct = MemberQ[activeIndices, m];
		sTri = scaleTri[allTris[[m]]];
		triCol = If[isAct,
			If[m == 1, RGBColor[0.95, 0.62, 0.24],
				If[m <= 4, RGBColor[0.96, 0.56, 0.20], RGBColor[0.91, 0.46, 0.18]]
			],
			If[m == 1, RGBColor[0.91, 0.93, 0.96],
				If[m <= 4, RGBColor[0.85, 0.88, 0.93], RGBColor[0.79, 0.83, 0.89]]
			]
		];
		edgeCol = If[m == 1,
			Directive[Thickness[0.0052], GrayLevel[0.08]],
			If[isAct,
				Directive[Thickness[0.0034], RGBColor[0.52, 0.20, 0.04]],
				Directive[Thickness[0.0022], GrayLevel[0.48]]
			]
		];
		{FaceForm[Directive[triCol, Opacity[If[isAct, 0.86, 0.62]]]], EdgeForm[edgeCol], Polygon[sTri]},
		{m, 1, 10}
	];

	nAct = Length[activeIndices];
	subStr = Switch[nAct,
		1, "1 aktivni trikotnik; V = " <> fmtNum[Min[vals]] <> " - " <> fmtNum[Max[vals]],
		3, "3 aktivni sosedi; V = " <> fmtNum[Min[vals]] <> " - " <> fmtNum[Max[vals]],
		_, ToString[nAct] <> " aktivnih sosedov; V = " <> fmtNum[Min[vals]] <> " - " <> fmtNum[Max[vals]]
	];

	Labeled[
		Graphics3D[
			{
				rimShadowGfx,
				dropLinesGfx,
				baseGfx,
				skirtGfx,
				surfGfx,
				borderGfx
			},
			PlotRange -> {{-1.42, 1.42}, {-1.40, 1.50}, {0.0, vMax}},
			BoxRatios -> {1.0, 1.03, 0.82},
			ViewPoint -> {1.05, -2.15, 2.05},
			ViewVertical -> {0, 0, 1},
			Axes -> {True, True, True},
			AxesEdge -> {{-1, -1}, {1, -1}, {-1, -1}},
			AxesLabel -> {
				Style["x / a", 11, FontFamily -> "Helvetica"],
				Style["y / a", 11, FontFamily -> "Helvetica"],
				Style["V", 12, Italic, FontFamily -> "Helvetica"]
			},
			Ticks -> {
				{-1, 0, 1},
				{-1, 0, 1},
				{0, 0.06, 0.12, 0.18, 0.24, 0.30, 0.36}
			},
			TicksStyle -> Directive[FontFamily -> "Helvetica", 9.5, GrayLevel[0.2]],
			BoxStyle -> Directive[GrayLevel[0.72], Thin],
			Lighting -> {{"Ambient", White}},
			Background -> White,
			ImageSize -> 375,
			ImagePadding -> {{34, 14}, {18, 6}}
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

p1 = makePanel["(a) Lastni trikotnik (i = j)", valsSelf, {1}];
p2 = makePanel["(b) Trije sosedi po stranicah", valsEdge, {2, 3, 4}];
p3 = makePanel["(c) \:0160est sosedov po ogli\:0161\:010dih", valsVert, {5, 6, 7, 8, 9, 10}];

colorBar = BarLegend[
	{potColor, {0.0, vMax}},
	LegendLayout -> "Row",
	LegendMarkerSize -> {380, 14},
	LegendLabel -> Style["Pointegrirani potencial V(x) nad dnom sklenjene 3D sklede (enako merilo, \[Sigma] = 1)", 10.5, FontFamily -> "Helvetica", GrayLevel[0.15]],
	LabelStyle -> Directive[FontFamily -> "Helvetica", 9.5, GrayLevel[0.2]],
	Ticks -> {0.0, 0.06, 0.12, 0.18, 0.24, 0.30, 0.36}
];

baseLegend = Row[
	{
		Graphics[{RGBColor[0.95, 0.56, 0.20], EdgeForm[{RGBColor[0.52, 0.20, 0.04], Thickness[0.08]}], Polygon[{{0,0},{1,0},{0.5,0.86}}]}, ImageSize -> 16],
		Style[" nabiti izvorni trikotnik(i) (sklenjena 3D skleda)     ", 10, FontFamily -> "Helvetica", GrayLevel[0.2]],
		Graphics[{RGBColor[0.84, 0.87, 0.92], EdgeForm[{GrayLevel[0.5], Thickness[0.06]}], Polygon[{{0,0},{1,0},{0.5,0.86}}]}, ImageSize -> 16],
		Style[" nenabiti sosedi     ", 10, FontFamily -> "Helvetica", GrayLevel[0.2]],
		Graphics[{White, EdgeForm[{Black, Thickness[0.12]}], Polygon[{{0,0},{1,0},{0.5,0.86}}]}, ImageSize -> 16],
		Style[" dno sklede \[Tau]\:2080", 10, FontFamily -> "Helvetica", GrayLevel[0.2]]
	},
	Alignment -> Center
];

fullFig = Column[
	{
		Grid[{{p1, p2, p3}}, Spacings -> {0.4, 0}],
		colorBar,
		baseLegend
	},
	Alignment -> Center,
	Spacings -> 0.55
];

Export["../Razumevanje/Images/fig_bem_neighbors_3d.png", fullFig, ImageResolution -> 260];
Print["DONE: ../Razumevanje/Images/fig_bem_neighbors_3d.png"];
