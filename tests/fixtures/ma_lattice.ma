//Maya ASCII 2025ff03 scene
//Name: ma_lattice.ma
//Last modified: Mon, Dec 21, 2026 10:11:25 AM
//Codeset: 1252
requires maya "2025ff03";
currentUnit -l centimeter -a degree -t film;
fileInfo "application" "maya";
fileInfo "product" "Maya 2025";
fileInfo "version" "2025";
fileInfo "cutIdentifier" "202409190603-cbdc5a7e54";
fileInfo "osv" "Windows 11 Pro v2009 (Build: 26200)";
fileInfo "UUID" "2FD3E253-485A-9B61-FA3D-069D62021527";
createNode transform -s -n "persp";
	rename -uid "BA4A7D07-4FE6-B1D4-4BD2-87988F384B10";
	setAttr ".v" no;
	setAttr ".t" -type "double3" 28 21 28 ;
	setAttr ".r" -type "double3" -27.938352729602379 44.999999999999972 -5.172681101354183e-14 ;
createNode camera -s -n "perspShape" -p "persp";
	rename -uid "08ACB324-4FCA-2498-44C8-0F82946AD2BF";
	setAttr -k off ".v" no;
	setAttr ".fl" 34.999999999999993;
	setAttr ".coi" 44.82186966202994;
	setAttr ".imn" -type "string" "persp";
	setAttr ".den" -type "string" "persp_depth";
	setAttr ".man" -type "string" "persp_mask";
	setAttr ".hc" -type "string" "viewSet -p %camera";
createNode transform -s -n "top";
	rename -uid "78D59192-4211-9CEF-2010-8488EB339A28";
	setAttr ".v" no;
	setAttr ".t" -type "double3" 0 1000.1 0 ;
	setAttr ".r" -type "double3" -90 0 0 ;
createNode camera -s -n "topShape" -p "top";
	rename -uid "2DB470EA-4935-EE60-F058-AFB2DF4E78FB";
	setAttr -k off ".v" no;
	setAttr ".rnd" no;
	setAttr ".coi" 1000.1;
	setAttr ".ow" 30;
	setAttr ".imn" -type "string" "top";
	setAttr ".den" -type "string" "top_depth";
	setAttr ".man" -type "string" "top_mask";
	setAttr ".hc" -type "string" "viewSet -t %camera";
	setAttr ".o" yes;
createNode transform -s -n "front";
	rename -uid "7CF8A495-432E-1647-D118-9F9735A7EC8D";
	setAttr ".v" no;
	setAttr ".t" -type "double3" 0 0 1000.1 ;
createNode camera -s -n "frontShape" -p "front";
	rename -uid "79B9C948-4D48-B6EF-B129-6490E84598B1";
	setAttr -k off ".v" no;
	setAttr ".rnd" no;
	setAttr ".coi" 1000.1;
	setAttr ".ow" 30;
	setAttr ".imn" -type "string" "front";
	setAttr ".den" -type "string" "front_depth";
	setAttr ".man" -type "string" "front_mask";
	setAttr ".hc" -type "string" "viewSet -f %camera";
	setAttr ".o" yes;
createNode transform -s -n "side";
	rename -uid "C71FE6CD-4118-6EF7-5E42-258FB246E423";
	setAttr ".v" no;
	setAttr ".t" -type "double3" 1000.1 0 0 ;
	setAttr ".r" -type "double3" 0 90 0 ;
createNode camera -s -n "sideShape" -p "side";
	rename -uid "198582B3-4AF2-D38B-7DE3-538F06F3924E";
	setAttr -k off ".v" no;
	setAttr ".rnd" no;
	setAttr ".coi" 1000.1;
	setAttr ".ow" 30;
	setAttr ".imn" -type "string" "side";
	setAttr ".den" -type "string" "side_depth";
	setAttr ".man" -type "string" "side_mask";
	setAttr ".hc" -type "string" "viewSet -s %camera";
	setAttr ".o" yes;
createNode transform -n "soft";
	rename -uid "B40747CD-48DA-EB23-B053-E6B2B440D113";
createNode mesh -n "softShape" -p "soft";
	rename -uid "6D6DA634-456D-BE85-F853-B19E6137FFD4";
	setAttr -k off ".v";
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr ".ndt" 0;
createNode mesh -n "softShapeOrig" -p "soft";
	rename -uid "CCF46713-4151-7935-67E7-A58685BEB539";
	setAttr -k off ".v";
	setAttr ".io" yes;
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr -s 6 ".gtag";
	setAttr ".gtag[0].gtagnm" -type "string" "back";
	setAttr ".gtag[0].gtagcmp" -type "componentList" 1 "f[12:19]";
	setAttr ".gtag[1].gtagnm" -type "string" "bottom";
	setAttr ".gtag[1].gtagcmp" -type "componentList" 1 "f[20:23]";
	setAttr ".gtag[2].gtagnm" -type "string" "front";
	setAttr ".gtag[2].gtagcmp" -type "componentList" 1 "f[0:7]";
	setAttr ".gtag[3].gtagnm" -type "string" "left";
	setAttr ".gtag[3].gtagcmp" -type "componentList" 1 "f[32:39]";
	setAttr ".gtag[4].gtagnm" -type "string" "right";
	setAttr ".gtag[4].gtagcmp" -type "componentList" 1 "f[24:31]";
	setAttr ".gtag[5].gtagnm" -type "string" "top";
	setAttr ".gtag[5].gtagcmp" -type "componentList" 1 "f[8:11]";
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr -s 59 ".uvst[0].uvsp[0:58]" -type "float2" 0.33000001 0 0.49666667
		 0 0.66333336 0 0.33000001 0.0625 0.49666667 0.0625 0.66333336 0.0625 0.33000001 0.125
		 0.49666667 0.125 0.66333336 0.125 0.33000001 0.1875 0.49666667 0.1875 0.66333336
		 0.1875 0.33000001 0.25 0.49666667 0.25 0.66333336 0.25 0.33000001 0.375 0.49666667
		 0.375 0.66333336 0.375 0.33000001 0.5 0.49666667 0.5 0.66333336 0.5 0.33000001 0.5625
		 0.49666667 0.5625 0.66333336 0.5625 0.33000001 0.625 0.49666667 0.625 0.66333336
		 0.625 0.33000001 0.6875 0.49666667 0.6875 0.66333336 0.6875 0.33000001 0.75 0.49666667
		 0.75 0.66333336 0.75 0.33000001 0.875 0.49666667 0.875 0.66333336 0.875 0.33000001
		 1 0.49666667 1 0.66333336 1 1 0 0.875 0 1 0.0625 0.875 0.0625 1 0.125 0.875 0.125
		 1 0.1875 0.875 0.1875 1 0.25 0.875 0.25 0 0 0.125 0 0 0.0625 0.125 0.0625 0 0.125
		 0.125 0.125 0 0.1875 0.125 0.1875 0 0.25 0.125 0.25;
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr -s 42 ".vt[0:41]"  -1 -2 1 0 -2 1 1 -2 1 -1 -1 1 0 -1 1 1 -1 1
		 -1 0 1 0 0 1 1 0 1 -1 1 1 0 1 1 1 1 1 -1 2 1 0 2 1 1 2 1 -1 2 0 0 2 0 1 2 0 -1 2 -1
		 0 2 -1 1 2 -1 -1 1 -1 0 1 -1 1 1 -1 -1 0 -1 0 0 -1 1 0 -1 -1 -1 -1 0 -1 -1 1 -1 -1
		 -1 -2 -1 0 -2 -1 1 -2 -1 -1 -2 0 0 -2 0 1 -2 0 1 -1 0 1 0 0 1 1 0 -1 -1 0 -1 0 0
		 -1 1 0;
	setAttr -s 80 ".ed[0:79]"  0 1 0 1 2 0 3 4 1 4 5 1 6 7 1 7 8 1 9 10 1
		 10 11 1 12 13 0 13 14 0 15 16 1 16 17 1 18 19 0 19 20 0 21 22 1 22 23 1 24 25 1 25 26 1
		 27 28 1 28 29 1 30 31 0 31 32 0 33 34 1 34 35 1 0 3 0 1 4 1 2 5 0 3 6 0 4 7 1 5 8 0
		 6 9 0 7 10 1 8 11 0 9 12 0 10 13 1 11 14 0 12 15 0 13 16 1 14 17 0 15 18 0 16 19 1
		 17 20 0 18 21 0 19 22 1 20 23 0 21 24 0 22 25 1 23 26 0 24 27 0 25 28 1 26 29 0 27 30 0
		 28 31 1 29 32 0 30 33 0 31 34 1 32 35 0 33 0 0 34 1 1 35 2 0 29 36 1 36 5 1 26 37 1
		 37 8 1 23 38 1 38 11 1 35 36 1 36 37 1 37 38 1 38 17 1 27 39 1 39 3 1 24 40 1 40 6 1
		 21 41 1 41 9 1 33 39 1 39 40 1 40 41 1 41 15 1;
	setAttr -s 40 -ch 160 ".fc[0:39]" -type "polyFaces" 
		f 4 0 25 -3 -25
		mu 0 4 0 1 4 3
		f 4 1 26 -4 -26
		mu 0 4 1 2 5 4
		f 4 2 28 -5 -28
		mu 0 4 3 4 7 6
		f 4 3 29 -6 -29
		mu 0 4 4 5 8 7
		f 4 4 31 -7 -31
		mu 0 4 6 7 10 9
		f 4 5 32 -8 -32
		mu 0 4 7 8 11 10
		f 4 6 34 -9 -34
		mu 0 4 9 10 13 12
		f 4 7 35 -10 -35
		mu 0 4 10 11 14 13
		f 4 8 37 -11 -37
		mu 0 4 12 13 16 15
		f 4 9 38 -12 -38
		mu 0 4 13 14 17 16
		f 4 10 40 -13 -40
		mu 0 4 15 16 19 18
		f 4 11 41 -14 -41
		mu 0 4 16 17 20 19
		f 4 12 43 -15 -43
		mu 0 4 18 19 22 21
		f 4 13 44 -16 -44
		mu 0 4 19 20 23 22
		f 4 14 46 -17 -46
		mu 0 4 21 22 25 24
		f 4 15 47 -18 -47
		mu 0 4 22 23 26 25
		f 4 16 49 -19 -49
		mu 0 4 24 25 28 27
		f 4 17 50 -20 -50
		mu 0 4 25 26 29 28
		f 4 18 52 -21 -52
		mu 0 4 27 28 31 30
		f 4 19 53 -22 -53
		mu 0 4 28 29 32 31
		f 4 20 55 -23 -55
		mu 0 4 30 31 34 33
		f 4 21 56 -24 -56
		mu 0 4 31 32 35 34
		f 4 22 58 -1 -58
		mu 0 4 33 34 37 36
		f 4 23 59 -2 -59
		mu 0 4 34 35 38 37
		f 4 -57 -54 60 -67
		mu 0 4 40 39 41 42
		f 4 -60 66 61 -27
		mu 0 4 2 40 42 5
		f 4 -61 -51 62 -68
		mu 0 4 42 41 43 44
		f 4 -62 67 63 -30
		mu 0 4 5 42 44 8
		f 4 -63 -48 64 -69
		mu 0 4 44 43 45 46
		f 4 -64 68 65 -33
		mu 0 4 8 44 46 11
		f 4 -65 -45 -42 -70
		mu 0 4 46 45 47 48
		f 4 -66 69 -39 -36
		mu 0 4 11 46 48 14
		f 4 54 76 -71 51
		mu 0 4 49 50 52 51
		f 4 57 24 -72 -77
		mu 0 4 50 0 3 52
		f 4 70 77 -73 48
		mu 0 4 51 52 54 53
		f 4 71 27 -74 -78
		mu 0 4 52 3 6 54
		f 4 72 78 -75 45
		mu 0 4 53 54 56 55
		f 4 73 30 -76 -79
		mu 0 4 54 6 9 56
		f 4 74 79 39 42
		mu 0 4 55 56 58 57
		f 4 75 33 36 -80
		mu 0 4 56 9 12 58;
	setAttr ".cd" -type "dataPolyComponent" Index_Data Edge 0 ;
	setAttr ".cvd" -type "dataPolyComponent" Index_Data Vertex 0 ;
	setAttr ".pd[0]" -type "dataPolyComponent" Index_Data UV 0 ;
	setAttr ".hfd" -type "dataPolyComponent" Index_Data Face 0 ;
	setAttr ".ndt" 0;
createNode transform -n "soft_ffdLattice";
	rename -uid "A05B9902-49E5-AF9A-D219-4F8B5E0E03C8";
	setAttr ".s" -type "double3" 2 4 2 ;
createNode lattice -n "soft_ffdLatticeShape" -p "soft_ffdLattice";
	rename -uid "CAB1CB3C-4911-EE15-AB15-A4BB8F78FB5A";
	setAttr -k off ".v";
	setAttr ".cc" -type "lattice" 2 5 2 20 -0.58808361758341876 -0.67457541303774904
		 -0.42453276348007313 0.56945673446309208 -0.56380122863713433 -0.47612776714522109 -0.7210005376126466
		 -0.24628213340528987 -0.73125217077900762 0.5901999865908929 -0.28620384716529856
		 -0.59292641481160424 -0.53774040542874302 0.16342606233601903 -0.68809901942517726 0.64718974076124558
		 0.099497216864785631 -0.62795174463892356 -0.46144852569125067 0.19834023732539008
		 -0.26187244720353997 0.6147226447196088 0.14396888244509326 -0.25991257625370895 -0.67787245832128118
		 0.30889611903918418 -0.59575908794903287 0.32599226733025238 0.4944815502379028 -0.73039637147628111 -0.71378185666622862
		 -0.4820589978466554 0.43284445845629277 0.28139448748666157 -0.72019941501688367
		 0.35297935640966327 -0.53317715816880706 -0.46507228821269053 0.29535650667193253 0.54278093175381936
		 -0.27340781181461232 0.39988349843184118 -0.63838051769649273 0.063716611202794649
		 0.72385447122850288 0.53721185512933545 0.012598251905725721 0.68756874778671451 -0.72670865969112186
		 0.42923422952433976 0.39480464316583813 0.30903288912748106 0.2090614108926136 0.62857046478262468 -0.3419368204399843
		 0.34036318996196874 0.54080008183123307 0.5841079282671976 0.6322854331064065 0.53651297013869192 ;
createNode transform -n "soft_ffdBase";
	rename -uid "E6865BEA-4EBF-1FD5-0ACB-6FA922506006";
	setAttr ".s" -type "double3" 2 4 2 ;
createNode baseLattice -n "soft_ffdBaseShape" -p "soft_ffdBase";
	rename -uid "43D4AC7F-439D-5CAF-775C-D79FFEFE5B7C";
	setAttr ".ihi" 0;
	setAttr -k off ".v";
createNode transform -n "lean";
	rename -uid "7981E491-4D9D-DF08-4D6E-3BAECF17EF25";
	setAttr ".t" -type "double3" 5 0 0 ;
createNode mesh -n "leanShape" -p "lean";
	rename -uid "036522E7-4197-844A-CE8A-FE892654CEA7";
	setAttr -k off ".v";
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr ".ndt" 0;
createNode mesh -n "leanShapeOrig" -p "lean";
	rename -uid "00864EF9-4469-B8AF-A727-F4AEA4266A75";
	setAttr -k off ".v";
	setAttr ".io" yes;
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr -s 6 ".gtag";
	setAttr ".gtag[0].gtagnm" -type "string" "back";
	setAttr ".gtag[0].gtagcmp" -type "componentList" 1 "f[12:19]";
	setAttr ".gtag[1].gtagnm" -type "string" "bottom";
	setAttr ".gtag[1].gtagcmp" -type "componentList" 1 "f[20:23]";
	setAttr ".gtag[2].gtagnm" -type "string" "front";
	setAttr ".gtag[2].gtagcmp" -type "componentList" 1 "f[0:7]";
	setAttr ".gtag[3].gtagnm" -type "string" "left";
	setAttr ".gtag[3].gtagcmp" -type "componentList" 1 "f[32:39]";
	setAttr ".gtag[4].gtagnm" -type "string" "right";
	setAttr ".gtag[4].gtagcmp" -type "componentList" 1 "f[24:31]";
	setAttr ".gtag[5].gtagnm" -type "string" "top";
	setAttr ".gtag[5].gtagcmp" -type "componentList" 1 "f[8:11]";
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr -s 59 ".uvst[0].uvsp[0:58]" -type "float2" 0.33000001 0 0.49666667
		 0 0.66333336 0 0.33000001 0.0625 0.49666667 0.0625 0.66333336 0.0625 0.33000001 0.125
		 0.49666667 0.125 0.66333336 0.125 0.33000001 0.1875 0.49666667 0.1875 0.66333336
		 0.1875 0.33000001 0.25 0.49666667 0.25 0.66333336 0.25 0.33000001 0.375 0.49666667
		 0.375 0.66333336 0.375 0.33000001 0.5 0.49666667 0.5 0.66333336 0.5 0.33000001 0.5625
		 0.49666667 0.5625 0.66333336 0.5625 0.33000001 0.625 0.49666667 0.625 0.66333336
		 0.625 0.33000001 0.6875 0.49666667 0.6875 0.66333336 0.6875 0.33000001 0.75 0.49666667
		 0.75 0.66333336 0.75 0.33000001 0.875 0.49666667 0.875 0.66333336 0.875 0.33000001
		 1 0.49666667 1 0.66333336 1 1 0 0.875 0 1 0.0625 0.875 0.0625 1 0.125 0.875 0.125
		 1 0.1875 0.875 0.1875 1 0.25 0.875 0.25 0 0 0.125 0 0 0.0625 0.125 0.0625 0 0.125
		 0.125 0.125 0 0.1875 0.125 0.1875 0 0.25 0.125 0.25;
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr -s 42 ".vt[0:41]"  -1 -2 1 0 -2 1 1 -2 1 -1 -1 1 0 -1 1 1 -1 1
		 -1 0 1 0 0 1 1 0 1 -1 1 1 0 1 1 1 1 1 -1 2 1 0 2 1 1 2 1 -1 2 0 0 2 0 1 2 0 -1 2 -1
		 0 2 -1 1 2 -1 -1 1 -1 0 1 -1 1 1 -1 -1 0 -1 0 0 -1 1 0 -1 -1 -1 -1 0 -1 -1 1 -1 -1
		 -1 -2 -1 0 -2 -1 1 -2 -1 -1 -2 0 0 -2 0 1 -2 0 1 -1 0 1 0 0 1 1 0 -1 -1 0 -1 0 0
		 -1 1 0;
	setAttr -s 80 ".ed[0:79]"  0 1 0 1 2 0 3 4 1 4 5 1 6 7 1 7 8 1 9 10 1
		 10 11 1 12 13 0 13 14 0 15 16 1 16 17 1 18 19 0 19 20 0 21 22 1 22 23 1 24 25 1 25 26 1
		 27 28 1 28 29 1 30 31 0 31 32 0 33 34 1 34 35 1 0 3 0 1 4 1 2 5 0 3 6 0 4 7 1 5 8 0
		 6 9 0 7 10 1 8 11 0 9 12 0 10 13 1 11 14 0 12 15 0 13 16 1 14 17 0 15 18 0 16 19 1
		 17 20 0 18 21 0 19 22 1 20 23 0 21 24 0 22 25 1 23 26 0 24 27 0 25 28 1 26 29 0 27 30 0
		 28 31 1 29 32 0 30 33 0 31 34 1 32 35 0 33 0 0 34 1 1 35 2 0 29 36 1 36 5 1 26 37 1
		 37 8 1 23 38 1 38 11 1 35 36 1 36 37 1 37 38 1 38 17 1 27 39 1 39 3 1 24 40 1 40 6 1
		 21 41 1 41 9 1 33 39 1 39 40 1 40 41 1 41 15 1;
	setAttr -s 40 -ch 160 ".fc[0:39]" -type "polyFaces" 
		f 4 0 25 -3 -25
		mu 0 4 0 1 4 3
		f 4 1 26 -4 -26
		mu 0 4 1 2 5 4
		f 4 2 28 -5 -28
		mu 0 4 3 4 7 6
		f 4 3 29 -6 -29
		mu 0 4 4 5 8 7
		f 4 4 31 -7 -31
		mu 0 4 6 7 10 9
		f 4 5 32 -8 -32
		mu 0 4 7 8 11 10
		f 4 6 34 -9 -34
		mu 0 4 9 10 13 12
		f 4 7 35 -10 -35
		mu 0 4 10 11 14 13
		f 4 8 37 -11 -37
		mu 0 4 12 13 16 15
		f 4 9 38 -12 -38
		mu 0 4 13 14 17 16
		f 4 10 40 -13 -40
		mu 0 4 15 16 19 18
		f 4 11 41 -14 -41
		mu 0 4 16 17 20 19
		f 4 12 43 -15 -43
		mu 0 4 18 19 22 21
		f 4 13 44 -16 -44
		mu 0 4 19 20 23 22
		f 4 14 46 -17 -46
		mu 0 4 21 22 25 24
		f 4 15 47 -18 -47
		mu 0 4 22 23 26 25
		f 4 16 49 -19 -49
		mu 0 4 24 25 28 27
		f 4 17 50 -20 -50
		mu 0 4 25 26 29 28
		f 4 18 52 -21 -52
		mu 0 4 27 28 31 30
		f 4 19 53 -22 -53
		mu 0 4 28 29 32 31
		f 4 20 55 -23 -55
		mu 0 4 30 31 34 33
		f 4 21 56 -24 -56
		mu 0 4 31 32 35 34
		f 4 22 58 -1 -58
		mu 0 4 33 34 37 36
		f 4 23 59 -2 -59
		mu 0 4 34 35 38 37
		f 4 -57 -54 60 -67
		mu 0 4 40 39 41 42
		f 4 -60 66 61 -27
		mu 0 4 2 40 42 5
		f 4 -61 -51 62 -68
		mu 0 4 42 41 43 44
		f 4 -62 67 63 -30
		mu 0 4 5 42 44 8
		f 4 -63 -48 64 -69
		mu 0 4 44 43 45 46
		f 4 -64 68 65 -33
		mu 0 4 8 44 46 11
		f 4 -65 -45 -42 -70
		mu 0 4 46 45 47 48
		f 4 -66 69 -39 -36
		mu 0 4 11 46 48 14
		f 4 54 76 -71 51
		mu 0 4 49 50 52 51
		f 4 57 24 -72 -77
		mu 0 4 50 0 3 52
		f 4 70 77 -73 48
		mu 0 4 51 52 54 53
		f 4 71 27 -74 -78
		mu 0 4 52 3 6 54
		f 4 72 78 -75 45
		mu 0 4 53 54 56 55
		f 4 73 30 -76 -79
		mu 0 4 54 6 9 56
		f 4 74 79 39 42
		mu 0 4 55 56 58 57
		f 4 75 33 36 -80
		mu 0 4 56 9 12 58;
	setAttr ".cd" -type "dataPolyComponent" Index_Data Edge 0 ;
	setAttr ".cvd" -type "dataPolyComponent" Index_Data Vertex 0 ;
	setAttr ".pd[0]" -type "dataPolyComponent" Index_Data UV 0 ;
	setAttr ".hfd" -type "dataPolyComponent" Index_Data Face 0 ;
	setAttr ".ndt" 0;
createNode transform -n "lean_ffdLattice";
	rename -uid "80429C35-4E32-6290-E189-638B193A3EF9";
	setAttr ".t" -type "double3" 5 0 0 ;
	setAttr ".s" -type "double3" 2 4 2 ;
createNode lattice -n "lean_ffdLatticeShape" -p "lean_ffdLattice";
	rename -uid "BE63C382-474B-2464-8B6C-43ACAEAC7ED1";
	setAttr -k off ".v";
	setAttr ".td" 3;
	setAttr ".cc" -type "lattice" 2 3 2 12 -0.65000000000000002 -0.59999999999999998
		 -0.5 0.34999999999999998 -0.59999999999999998 -0.5 -0.5 0 -0.5 0.5 0 -0.5 -0.34999999999999998
		 0.59999999999999998 -0.5 0.65000000000000002 0.59999999999999998 -0.5 -0.65000000000000002
		 -0.59999999999999998 0.5 0.34999999999999998 -0.59999999999999998 0.5 -0.5 0 0.5 0.5
		 0 0.5 -0.34999999999999998 0.59999999999999998 0.5 0.65000000000000002 0.59999999999999998
		 0.5 ;
createNode transform -n "lean_ffdBase";
	rename -uid "73F41DD0-4E01-33F3-34ED-6C95F2B283B7";
	setAttr ".t" -type "double3" 5 0 0 ;
	setAttr ".s" -type "double3" 2 4 2 ;
createNode baseLattice -n "lean_ffdBaseShape" -p "lean_ffdBase";
	rename -uid "92AE4122-4265-EE55-99CF-D5B4C14B1777";
	setAttr ".ihi" 0;
	setAttr -k off ".v";
createNode transform -n "puff";
	rename -uid "5616A7D8-4292-CD60-150E-21A754228361";
	setAttr ".t" -type "double3" 10 0 0 ;
createNode mesh -n "puffShape" -p "puff";
	rename -uid "4A41429A-4D7C-6826-77A6-56B3053D1D04";
	setAttr -k off ".v";
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr ".ndt" 0;
createNode mesh -n "puffShapeOrig" -p "puff";
	rename -uid "120696B7-444B-FA19-BFDE-5096CB70716D";
	setAttr -k off ".v";
	setAttr ".io" yes;
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr -s 6 ".gtag";
	setAttr ".gtag[0].gtagnm" -type "string" "back";
	setAttr ".gtag[0].gtagcmp" -type "componentList" 1 "f[12:19]";
	setAttr ".gtag[1].gtagnm" -type "string" "bottom";
	setAttr ".gtag[1].gtagcmp" -type "componentList" 1 "f[20:23]";
	setAttr ".gtag[2].gtagnm" -type "string" "front";
	setAttr ".gtag[2].gtagcmp" -type "componentList" 1 "f[0:7]";
	setAttr ".gtag[3].gtagnm" -type "string" "left";
	setAttr ".gtag[3].gtagcmp" -type "componentList" 1 "f[32:39]";
	setAttr ".gtag[4].gtagnm" -type "string" "right";
	setAttr ".gtag[4].gtagcmp" -type "componentList" 1 "f[24:31]";
	setAttr ".gtag[5].gtagnm" -type "string" "top";
	setAttr ".gtag[5].gtagcmp" -type "componentList" 1 "f[8:11]";
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr -s 59 ".uvst[0].uvsp[0:58]" -type "float2" 0.33000001 0 0.49666667
		 0 0.66333336 0 0.33000001 0.0625 0.49666667 0.0625 0.66333336 0.0625 0.33000001 0.125
		 0.49666667 0.125 0.66333336 0.125 0.33000001 0.1875 0.49666667 0.1875 0.66333336
		 0.1875 0.33000001 0.25 0.49666667 0.25 0.66333336 0.25 0.33000001 0.375 0.49666667
		 0.375 0.66333336 0.375 0.33000001 0.5 0.49666667 0.5 0.66333336 0.5 0.33000001 0.5625
		 0.49666667 0.5625 0.66333336 0.5625 0.33000001 0.625 0.49666667 0.625 0.66333336
		 0.625 0.33000001 0.6875 0.49666667 0.6875 0.66333336 0.6875 0.33000001 0.75 0.49666667
		 0.75 0.66333336 0.75 0.33000001 0.875 0.49666667 0.875 0.66333336 0.875 0.33000001
		 1 0.49666667 1 0.66333336 1 1 0 0.875 0 1 0.0625 0.875 0.0625 1 0.125 0.875 0.125
		 1 0.1875 0.875 0.1875 1 0.25 0.875 0.25 0 0 0.125 0 0 0.0625 0.125 0.0625 0 0.125
		 0.125 0.125 0 0.1875 0.125 0.1875 0 0.25 0.125 0.25;
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr -s 42 ".vt[0:41]"  -1 -2 1 0 -2 1 1 -2 1 -1 -1 1 0 -1 1 1 -1 1
		 -1 0 1 0 0 1 1 0 1 -1 1 1 0 1 1 1 1 1 -1 2 1 0 2 1 1 2 1 -1 2 0 0 2 0 1 2 0 -1 2 -1
		 0 2 -1 1 2 -1 -1 1 -1 0 1 -1 1 1 -1 -1 0 -1 0 0 -1 1 0 -1 -1 -1 -1 0 -1 -1 1 -1 -1
		 -1 -2 -1 0 -2 -1 1 -2 -1 -1 -2 0 0 -2 0 1 -2 0 1 -1 0 1 0 0 1 1 0 -1 -1 0 -1 0 0
		 -1 1 0;
	setAttr -s 80 ".ed[0:79]"  0 1 0 1 2 0 3 4 1 4 5 1 6 7 1 7 8 1 9 10 1
		 10 11 1 12 13 0 13 14 0 15 16 1 16 17 1 18 19 0 19 20 0 21 22 1 22 23 1 24 25 1 25 26 1
		 27 28 1 28 29 1 30 31 0 31 32 0 33 34 1 34 35 1 0 3 0 1 4 1 2 5 0 3 6 0 4 7 1 5 8 0
		 6 9 0 7 10 1 8 11 0 9 12 0 10 13 1 11 14 0 12 15 0 13 16 1 14 17 0 15 18 0 16 19 1
		 17 20 0 18 21 0 19 22 1 20 23 0 21 24 0 22 25 1 23 26 0 24 27 0 25 28 1 26 29 0 27 30 0
		 28 31 1 29 32 0 30 33 0 31 34 1 32 35 0 33 0 0 34 1 1 35 2 0 29 36 1 36 5 1 26 37 1
		 37 8 1 23 38 1 38 11 1 35 36 1 36 37 1 37 38 1 38 17 1 27 39 1 39 3 1 24 40 1 40 6 1
		 21 41 1 41 9 1 33 39 1 39 40 1 40 41 1 41 15 1;
	setAttr -s 40 -ch 160 ".fc[0:39]" -type "polyFaces" 
		f 4 0 25 -3 -25
		mu 0 4 0 1 4 3
		f 4 1 26 -4 -26
		mu 0 4 1 2 5 4
		f 4 2 28 -5 -28
		mu 0 4 3 4 7 6
		f 4 3 29 -6 -29
		mu 0 4 4 5 8 7
		f 4 4 31 -7 -31
		mu 0 4 6 7 10 9
		f 4 5 32 -8 -32
		mu 0 4 7 8 11 10
		f 4 6 34 -9 -34
		mu 0 4 9 10 13 12
		f 4 7 35 -10 -35
		mu 0 4 10 11 14 13
		f 4 8 37 -11 -37
		mu 0 4 12 13 16 15
		f 4 9 38 -12 -38
		mu 0 4 13 14 17 16
		f 4 10 40 -13 -40
		mu 0 4 15 16 19 18
		f 4 11 41 -14 -41
		mu 0 4 16 17 20 19
		f 4 12 43 -15 -43
		mu 0 4 18 19 22 21
		f 4 13 44 -16 -44
		mu 0 4 19 20 23 22
		f 4 14 46 -17 -46
		mu 0 4 21 22 25 24
		f 4 15 47 -18 -47
		mu 0 4 22 23 26 25
		f 4 16 49 -19 -49
		mu 0 4 24 25 28 27
		f 4 17 50 -20 -50
		mu 0 4 25 26 29 28
		f 4 18 52 -21 -52
		mu 0 4 27 28 31 30
		f 4 19 53 -22 -53
		mu 0 4 28 29 32 31
		f 4 20 55 -23 -55
		mu 0 4 30 31 34 33
		f 4 21 56 -24 -56
		mu 0 4 31 32 35 34
		f 4 22 58 -1 -58
		mu 0 4 33 34 37 36
		f 4 23 59 -2 -59
		mu 0 4 34 35 38 37
		f 4 -57 -54 60 -67
		mu 0 4 40 39 41 42
		f 4 -60 66 61 -27
		mu 0 4 2 40 42 5
		f 4 -61 -51 62 -68
		mu 0 4 42 41 43 44
		f 4 -62 67 63 -30
		mu 0 4 5 42 44 8
		f 4 -63 -48 64 -69
		mu 0 4 44 43 45 46
		f 4 -64 68 65 -33
		mu 0 4 8 44 46 11
		f 4 -65 -45 -42 -70
		mu 0 4 46 45 47 48
		f 4 -66 69 -39 -36
		mu 0 4 11 46 48 14
		f 4 54 76 -71 51
		mu 0 4 49 50 52 51
		f 4 57 24 -72 -77
		mu 0 4 50 0 3 52
		f 4 70 77 -73 48
		mu 0 4 51 52 54 53
		f 4 71 27 -74 -78
		mu 0 4 52 3 6 54
		f 4 72 78 -75 45
		mu 0 4 53 54 56 55
		f 4 73 30 -76 -79
		mu 0 4 54 6 9 56
		f 4 74 79 39 42
		mu 0 4 55 56 58 57
		f 4 75 33 36 -80
		mu 0 4 56 9 12 58;
	setAttr ".cd" -type "dataPolyComponent" Index_Data Edge 0 ;
	setAttr ".cvd" -type "dataPolyComponent" Index_Data Vertex 0 ;
	setAttr ".pd[0]" -type "dataPolyComponent" Index_Data UV 0 ;
	setAttr ".hfd" -type "dataPolyComponent" Index_Data Face 0 ;
	setAttr ".ndt" 0;
createNode transform -n "puff_ffdLattice";
	rename -uid "292FB346-4C7C-53FC-B60B-4EBFA37B011C";
	setAttr ".t" -type "double3" 10 0 0 ;
	setAttr ".s" -type "double3" 2 4 2 ;
createNode lattice -n "puff_ffdLatticeShape" -p "puff_ffdLattice";
	rename -uid "713A12CD-4944-DBF6-D22A-1682B56DC8CE";
	setAttr -k off ".v";
	setAttr ".td" 4;
	setAttr ".cc" -type "lattice" 2 4 2 16 -0.31226109408455588 -0.59312624357595167
		 -0.40235231686317036 0.31467011100934211 -0.62619258315154291 -0.55452514843338641 -0.3300161097437293
		 0.055673880887302019 -0.51295083129017782 0.5247199545720187 0.025025246554089553
		 -0.34036008108212934 -0.42643557273616561 0.41321463639998368 -0.33903760669514255 0.42938558266581239
		 0.35876308026577514 -0.27113439801800437 -0.73871853597220571 0.48084764314988288
		 -0.66597581054672772 0.36666804184043056 0.49248136517067825 -0.45543824813387218 -0.45281506144749079
		 -0.4600523978587539 0.47810266565070653 0.6857109870631497 -0.70970934939993069 0.47459370047466548 -0.41792389726266277
		 -0.38633195286805683 0.600746010652212 0.68199223484925753 -0.27745613440971811 0.45764825860584929 -0.60770223395292544
		 0.10956238789002204 0.58432635794209409 0.32546045289555448 0.0047755309118517886
		 0.36597843340976788 -0.69145210275913405 0.27947720966565515 0.63411649423626038 0.38137330964926897
		 0.25204680169253191 0.45947325056266397 ;
createNode transform -n "puff_ffdBase";
	rename -uid "3B3BC7B6-4111-8D6F-9FA3-51A62445762E";
	setAttr ".t" -type "double3" 10 0 0 ;
	setAttr ".s" -type "double3" 2 4 2 ;
createNode baseLattice -n "puff_ffdBaseShape" -p "puff_ffdBase";
	rename -uid "E8FA498C-489B-CD27-179B-66A4A6822473";
	setAttr ".ihi" 0;
	setAttr -k off ".v";
createNode transform -n "wave";
	rename -uid "81FC4564-4DD7-010E-F411-D2909EDCC4C4";
	setAttr ".t" -type "double3" 15 0 0 ;
createNode mesh -n "waveShape" -p "wave";
	rename -uid "A90DD288-46CF-F56B-2335-EE9875A91674";
	setAttr -k off ".v";
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr ".ndt" 0;
createNode mesh -n "waveShapeOrig" -p "wave";
	rename -uid "5A4BF2EC-46B8-4D14-C7D4-63A7467F74DE";
	setAttr -k off ".v";
	setAttr ".io" yes;
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr -s 6 ".gtag";
	setAttr ".gtag[0].gtagnm" -type "string" "back";
	setAttr ".gtag[0].gtagcmp" -type "componentList" 1 "f[12:19]";
	setAttr ".gtag[1].gtagnm" -type "string" "bottom";
	setAttr ".gtag[1].gtagcmp" -type "componentList" 1 "f[20:23]";
	setAttr ".gtag[2].gtagnm" -type "string" "front";
	setAttr ".gtag[2].gtagcmp" -type "componentList" 1 "f[0:7]";
	setAttr ".gtag[3].gtagnm" -type "string" "left";
	setAttr ".gtag[3].gtagcmp" -type "componentList" 1 "f[32:39]";
	setAttr ".gtag[4].gtagnm" -type "string" "right";
	setAttr ".gtag[4].gtagcmp" -type "componentList" 1 "f[24:31]";
	setAttr ".gtag[5].gtagnm" -type "string" "top";
	setAttr ".gtag[5].gtagcmp" -type "componentList" 1 "f[8:11]";
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr -s 59 ".uvst[0].uvsp[0:58]" -type "float2" 0.33000001 0 0.49666667
		 0 0.66333336 0 0.33000001 0.0625 0.49666667 0.0625 0.66333336 0.0625 0.33000001 0.125
		 0.49666667 0.125 0.66333336 0.125 0.33000001 0.1875 0.49666667 0.1875 0.66333336
		 0.1875 0.33000001 0.25 0.49666667 0.25 0.66333336 0.25 0.33000001 0.375 0.49666667
		 0.375 0.66333336 0.375 0.33000001 0.5 0.49666667 0.5 0.66333336 0.5 0.33000001 0.5625
		 0.49666667 0.5625 0.66333336 0.5625 0.33000001 0.625 0.49666667 0.625 0.66333336
		 0.625 0.33000001 0.6875 0.49666667 0.6875 0.66333336 0.6875 0.33000001 0.75 0.49666667
		 0.75 0.66333336 0.75 0.33000001 0.875 0.49666667 0.875 0.66333336 0.875 0.33000001
		 1 0.49666667 1 0.66333336 1 1 0 0.875 0 1 0.0625 0.875 0.0625 1 0.125 0.875 0.125
		 1 0.1875 0.875 0.1875 1 0.25 0.875 0.25 0 0 0.125 0 0 0.0625 0.125 0.0625 0 0.125
		 0.125 0.125 0 0.1875 0.125 0.1875 0 0.25 0.125 0.25;
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr -s 42 ".vt[0:41]"  -1 -2 1 0 -2 1 1 -2 1 -1 -1 1 0 -1 1 1 -1 1
		 -1 0 1 0 0 1 1 0 1 -1 1 1 0 1 1 1 1 1 -1 2 1 0 2 1 1 2 1 -1 2 0 0 2 0 1 2 0 -1 2 -1
		 0 2 -1 1 2 -1 -1 1 -1 0 1 -1 1 1 -1 -1 0 -1 0 0 -1 1 0 -1 -1 -1 -1 0 -1 -1 1 -1 -1
		 -1 -2 -1 0 -2 -1 1 -2 -1 -1 -2 0 0 -2 0 1 -2 0 1 -1 0 1 0 0 1 1 0 -1 -1 0 -1 0 0
		 -1 1 0;
	setAttr -s 80 ".ed[0:79]"  0 1 0 1 2 0 3 4 1 4 5 1 6 7 1 7 8 1 9 10 1
		 10 11 1 12 13 0 13 14 0 15 16 1 16 17 1 18 19 0 19 20 0 21 22 1 22 23 1 24 25 1 25 26 1
		 27 28 1 28 29 1 30 31 0 31 32 0 33 34 1 34 35 1 0 3 0 1 4 1 2 5 0 3 6 0 4 7 1 5 8 0
		 6 9 0 7 10 1 8 11 0 9 12 0 10 13 1 11 14 0 12 15 0 13 16 1 14 17 0 15 18 0 16 19 1
		 17 20 0 18 21 0 19 22 1 20 23 0 21 24 0 22 25 1 23 26 0 24 27 0 25 28 1 26 29 0 27 30 0
		 28 31 1 29 32 0 30 33 0 31 34 1 32 35 0 33 0 0 34 1 1 35 2 0 29 36 1 36 5 1 26 37 1
		 37 8 1 23 38 1 38 11 1 35 36 1 36 37 1 37 38 1 38 17 1 27 39 1 39 3 1 24 40 1 40 6 1
		 21 41 1 41 9 1 33 39 1 39 40 1 40 41 1 41 15 1;
	setAttr -s 40 -ch 160 ".fc[0:39]" -type "polyFaces" 
		f 4 0 25 -3 -25
		mu 0 4 0 1 4 3
		f 4 1 26 -4 -26
		mu 0 4 1 2 5 4
		f 4 2 28 -5 -28
		mu 0 4 3 4 7 6
		f 4 3 29 -6 -29
		mu 0 4 4 5 8 7
		f 4 4 31 -7 -31
		mu 0 4 6 7 10 9
		f 4 5 32 -8 -32
		mu 0 4 7 8 11 10
		f 4 6 34 -9 -34
		mu 0 4 9 10 13 12
		f 4 7 35 -10 -35
		mu 0 4 10 11 14 13
		f 4 8 37 -11 -37
		mu 0 4 12 13 16 15
		f 4 9 38 -12 -38
		mu 0 4 13 14 17 16
		f 4 10 40 -13 -40
		mu 0 4 15 16 19 18
		f 4 11 41 -14 -41
		mu 0 4 16 17 20 19
		f 4 12 43 -15 -43
		mu 0 4 18 19 22 21
		f 4 13 44 -16 -44
		mu 0 4 19 20 23 22
		f 4 14 46 -17 -46
		mu 0 4 21 22 25 24
		f 4 15 47 -18 -47
		mu 0 4 22 23 26 25
		f 4 16 49 -19 -49
		mu 0 4 24 25 28 27
		f 4 17 50 -20 -50
		mu 0 4 25 26 29 28
		f 4 18 52 -21 -52
		mu 0 4 27 28 31 30
		f 4 19 53 -22 -53
		mu 0 4 28 29 32 31
		f 4 20 55 -23 -55
		mu 0 4 30 31 34 33
		f 4 21 56 -24 -56
		mu 0 4 31 32 35 34
		f 4 22 58 -1 -58
		mu 0 4 33 34 37 36
		f 4 23 59 -2 -59
		mu 0 4 34 35 38 37
		f 4 -57 -54 60 -67
		mu 0 4 40 39 41 42
		f 4 -60 66 61 -27
		mu 0 4 2 40 42 5
		f 4 -61 -51 62 -68
		mu 0 4 42 41 43 44
		f 4 -62 67 63 -30
		mu 0 4 5 42 44 8
		f 4 -63 -48 64 -69
		mu 0 4 44 43 45 46
		f 4 -64 68 65 -33
		mu 0 4 8 44 46 11
		f 4 -65 -45 -42 -70
		mu 0 4 46 45 47 48
		f 4 -66 69 -39 -36
		mu 0 4 11 46 48 14
		f 4 54 76 -71 51
		mu 0 4 49 50 52 51
		f 4 57 24 -72 -77
		mu 0 4 50 0 3 52
		f 4 70 77 -73 48
		mu 0 4 51 52 54 53
		f 4 71 27 -74 -78
		mu 0 4 52 3 6 54
		f 4 72 78 -75 45
		mu 0 4 53 54 56 55
		f 4 73 30 -76 -79
		mu 0 4 54 6 9 56
		f 4 74 79 39 42
		mu 0 4 55 56 58 57
		f 4 75 33 36 -80
		mu 0 4 56 9 12 58;
	setAttr ".cd" -type "dataPolyComponent" Index_Data Edge 0 ;
	setAttr ".cvd" -type "dataPolyComponent" Index_Data Vertex 0 ;
	setAttr ".pd[0]" -type "dataPolyComponent" Index_Data UV 0 ;
	setAttr ".hfd" -type "dataPolyComponent" Index_Data Face 0 ;
	setAttr ".ndt" 0;
createNode transform -n "wave_ffdLattice";
	rename -uid "25AC8F87-424E-C9A6-731F-288A84D57A93";
	setAttr ".t" -type "double3" 15 0 0 ;
	setAttr ".s" -type "double3" 2 4 2 ;
createNode lattice -n "wave_ffdLatticeShape" -p "wave_ffdLattice";
	rename -uid "3BAF4496-4681-55C3-91B6-0AA3D2CDCEBA";
	setAttr -k off ".v";
	setAttr ".sd" 3;
	setAttr ".ud" 3;
	setAttr ".cc" -type "lattice" 3 5 3 45 -0.56537321355263725 -0.46682938814680403
		 -0.27345103723745234 0.22549278643735104 -0.48587130247893762 -0.6766987305504546 0.57648902142050451
		 -0.35017812757516992 -0.70761075677481 -0.3600152546469636 -0.06274340793276173 -0.35106343940171697 -0.11944240138531903
		 -0.31665010411941058 -0.6664789827328319 0.64456771551013814 -0.33374140006769504
		 -0.34958821555165448 -0.64561840727691777 -0.1688484061139513 -0.5799731738838283 0.24246302529544539
		 0.17631439937333027 -0.34696070760716624 0.31351918364893216 -0.17442464980925509
		 -0.29757395213338034 -0.31283381131309018 0.30703449389423937 -0.67572475733455428 -0.23603146228896776
		 0.1397092695245149 -0.62041281836612172 0.52433002199338952 0.065491926004725198
		 -0.74287853092194722 -0.51700527042003319 0.49191732820813472 -0.70705766922191726 -0.067682057319066957
		 0.36023116149811873 -0.63657708663463608 0.66307762590761055 0.35552116866407441
		 -0.62408259431727309 -0.40475317143201106 -0.49225428346461081 0.058796374704563836 0.02158621294105717
		 -0.73647875428891574 0.014054720469153237 0.58029282510244706 -0.29511143122413852
		 0.14115144204904501 -0.55381054655436568 -0.30051058383986351 -0.19823145314483787 0.13596895420101562
		 -0.23370380125356049 0.13952744566908859 0.7358286444910791 -0.30208075246527594
		 -0.049306591066149263 -0.72371219805486653 -0.24988335904932168 -0.17436753386028603 0.1591664716626866
		 0.11993651018785706 -0.13663025498420756 0.65325099101609807 -0.17691284562806292
		 0.16325523926269353 -0.62387112172146142 0.17369477302685077 -0.067918280235858774 0.096260970850061689
		 0.47825753817066891 -0.026386161116638274 0.73544508861888214 0.32483733483691529
		 0.013290523549527755 -0.69890619162591583 0.42131791912150091 -0.11762155414140996 -0.15164691829034138
		 0.35218668163811151 0.062033198718909111 0.39648332633510946 0.37026969627916728
		 0.043218584082980849 -0.41189995877524932 -0.72300355338810496 0.69976650502897608 0.23925062135948638
		 -0.31833748485516555 0.59809839295390099 0.6250702299152292 -0.51098362770299988
		 0.33926085916878679 -0.43285521715714548 -0.46887608919065621 0.28367380792151242 -0.085167502476118817
		 -0.38847916344840744 0.65575562338679749 0.72339850323244648 -0.13760066718289238
		 0.33500182998594774 -0.6992678159887018 -0.068195038982714506 0.26275044333307285 0.0088193621217527718
		 -0.072218728322520909 0.2644900753706827 0.74015297172351524 0.078634146368009972
		 0.42520375607875144 -0.68857888461890249 0.42446846324230747 0.74655136085235696 0.21851060063812117
		 0.49401902910143008 0.72750031566066653 0.71681240252871337 0.21690471837874281 0.68587146399470211 -0.33557231093921974
		 0.33071930526321575 0.26154786052262408 0.20015416894205712 0.67021776363964491 0.48973671313076911 0.37968239763510508
		 0.45950627637727182 0.31553683825174167 ;
createNode transform -n "wave_ffdBase";
	rename -uid "5ECD76B4-4AD5-29A3-98F7-758E164E953A";
	setAttr ".t" -type "double3" 15 0 0 ;
	setAttr ".s" -type "double3" 2 4 2 ;
createNode baseLattice -n "wave_ffdBaseShape" -p "wave_ffdBase";
	rename -uid "84A4441E-49C6-9B25-5F70-099657A31877";
	setAttr ".ihi" 0;
	setAttr -k off ".v";
createNode transform -n "spill";
	rename -uid "55E9AB9F-4FF5-673E-FA1F-B982A9367CD5";
	setAttr ".t" -type "double3" 20.6 1.5 0.3 ;
createNode mesh -n "spillShape" -p "spill";
	rename -uid "59A40CC4-47DC-B77A-6323-CAAC42C13FC0";
	setAttr -k off ".v";
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr ".ndt" 0;
createNode mesh -n "spillShapeOrig" -p "spill";
	rename -uid "32722316-4919-013F-B5B6-049C57B89AD2";
	setAttr -k off ".v";
	setAttr ".io" yes;
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr -s 6 ".gtag";
	setAttr ".gtag[0].gtagnm" -type "string" "back";
	setAttr ".gtag[0].gtagcmp" -type "componentList" 1 "f[12:19]";
	setAttr ".gtag[1].gtagnm" -type "string" "bottom";
	setAttr ".gtag[1].gtagcmp" -type "componentList" 1 "f[20:23]";
	setAttr ".gtag[2].gtagnm" -type "string" "front";
	setAttr ".gtag[2].gtagcmp" -type "componentList" 1 "f[0:7]";
	setAttr ".gtag[3].gtagnm" -type "string" "left";
	setAttr ".gtag[3].gtagcmp" -type "componentList" 1 "f[32:39]";
	setAttr ".gtag[4].gtagnm" -type "string" "right";
	setAttr ".gtag[4].gtagcmp" -type "componentList" 1 "f[24:31]";
	setAttr ".gtag[5].gtagnm" -type "string" "top";
	setAttr ".gtag[5].gtagcmp" -type "componentList" 1 "f[8:11]";
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr -s 59 ".uvst[0].uvsp[0:58]" -type "float2" 0.33000001 0 0.49666667
		 0 0.66333336 0 0.33000001 0.0625 0.49666667 0.0625 0.66333336 0.0625 0.33000001 0.125
		 0.49666667 0.125 0.66333336 0.125 0.33000001 0.1875 0.49666667 0.1875 0.66333336
		 0.1875 0.33000001 0.25 0.49666667 0.25 0.66333336 0.25 0.33000001 0.375 0.49666667
		 0.375 0.66333336 0.375 0.33000001 0.5 0.49666667 0.5 0.66333336 0.5 0.33000001 0.5625
		 0.49666667 0.5625 0.66333336 0.5625 0.33000001 0.625 0.49666667 0.625 0.66333336
		 0.625 0.33000001 0.6875 0.49666667 0.6875 0.66333336 0.6875 0.33000001 0.75 0.49666667
		 0.75 0.66333336 0.75 0.33000001 0.875 0.49666667 0.875 0.66333336 0.875 0.33000001
		 1 0.49666667 1 0.66333336 1 1 0 0.875 0 1 0.0625 0.875 0.0625 1 0.125 0.875 0.125
		 1 0.1875 0.875 0.1875 1 0.25 0.875 0.25 0 0 0.125 0 0 0.0625 0.125 0.0625 0 0.125
		 0.125 0.125 0 0.1875 0.125 0.1875 0 0.25 0.125 0.25;
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr -s 42 ".vt[0:41]"  -1 -2 1 0 -2 1 1 -2 1 -1 -1 1 0 -1 1 1 -1 1
		 -1 0 1 0 0 1 1 0 1 -1 1 1 0 1 1 1 1 1 -1 2 1 0 2 1 1 2 1 -1 2 0 0 2 0 1 2 0 -1 2 -1
		 0 2 -1 1 2 -1 -1 1 -1 0 1 -1 1 1 -1 -1 0 -1 0 0 -1 1 0 -1 -1 -1 -1 0 -1 -1 1 -1 -1
		 -1 -2 -1 0 -2 -1 1 -2 -1 -1 -2 0 0 -2 0 1 -2 0 1 -1 0 1 0 0 1 1 0 -1 -1 0 -1 0 0
		 -1 1 0;
	setAttr -s 80 ".ed[0:79]"  0 1 0 1 2 0 3 4 1 4 5 1 6 7 1 7 8 1 9 10 1
		 10 11 1 12 13 0 13 14 0 15 16 1 16 17 1 18 19 0 19 20 0 21 22 1 22 23 1 24 25 1 25 26 1
		 27 28 1 28 29 1 30 31 0 31 32 0 33 34 1 34 35 1 0 3 0 1 4 1 2 5 0 3 6 0 4 7 1 5 8 0
		 6 9 0 7 10 1 8 11 0 9 12 0 10 13 1 11 14 0 12 15 0 13 16 1 14 17 0 15 18 0 16 19 1
		 17 20 0 18 21 0 19 22 1 20 23 0 21 24 0 22 25 1 23 26 0 24 27 0 25 28 1 26 29 0 27 30 0
		 28 31 1 29 32 0 30 33 0 31 34 1 32 35 0 33 0 0 34 1 1 35 2 0 29 36 1 36 5 1 26 37 1
		 37 8 1 23 38 1 38 11 1 35 36 1 36 37 1 37 38 1 38 17 1 27 39 1 39 3 1 24 40 1 40 6 1
		 21 41 1 41 9 1 33 39 1 39 40 1 40 41 1 41 15 1;
	setAttr -s 40 -ch 160 ".fc[0:39]" -type "polyFaces" 
		f 4 0 25 -3 -25
		mu 0 4 0 1 4 3
		f 4 1 26 -4 -26
		mu 0 4 1 2 5 4
		f 4 2 28 -5 -28
		mu 0 4 3 4 7 6
		f 4 3 29 -6 -29
		mu 0 4 4 5 8 7
		f 4 4 31 -7 -31
		mu 0 4 6 7 10 9
		f 4 5 32 -8 -32
		mu 0 4 7 8 11 10
		f 4 6 34 -9 -34
		mu 0 4 9 10 13 12
		f 4 7 35 -10 -35
		mu 0 4 10 11 14 13
		f 4 8 37 -11 -37
		mu 0 4 12 13 16 15
		f 4 9 38 -12 -38
		mu 0 4 13 14 17 16
		f 4 10 40 -13 -40
		mu 0 4 15 16 19 18
		f 4 11 41 -14 -41
		mu 0 4 16 17 20 19
		f 4 12 43 -15 -43
		mu 0 4 18 19 22 21
		f 4 13 44 -16 -44
		mu 0 4 19 20 23 22
		f 4 14 46 -17 -46
		mu 0 4 21 22 25 24
		f 4 15 47 -18 -47
		mu 0 4 22 23 26 25
		f 4 16 49 -19 -49
		mu 0 4 24 25 28 27
		f 4 17 50 -20 -50
		mu 0 4 25 26 29 28
		f 4 18 52 -21 -52
		mu 0 4 27 28 31 30
		f 4 19 53 -22 -53
		mu 0 4 28 29 32 31
		f 4 20 55 -23 -55
		mu 0 4 30 31 34 33
		f 4 21 56 -24 -56
		mu 0 4 31 32 35 34
		f 4 22 58 -1 -58
		mu 0 4 33 34 37 36
		f 4 23 59 -2 -59
		mu 0 4 34 35 38 37
		f 4 -57 -54 60 -67
		mu 0 4 40 39 41 42
		f 4 -60 66 61 -27
		mu 0 4 2 40 42 5
		f 4 -61 -51 62 -68
		mu 0 4 42 41 43 44
		f 4 -62 67 63 -30
		mu 0 4 5 42 44 8
		f 4 -63 -48 64 -69
		mu 0 4 44 43 45 46
		f 4 -64 68 65 -33
		mu 0 4 8 44 46 11
		f 4 -65 -45 -42 -70
		mu 0 4 46 45 47 48
		f 4 -66 69 -39 -36
		mu 0 4 11 46 48 14
		f 4 54 76 -71 51
		mu 0 4 49 50 52 51
		f 4 57 24 -72 -77
		mu 0 4 50 0 3 52
		f 4 70 77 -73 48
		mu 0 4 51 52 54 53
		f 4 71 27 -74 -78
		mu 0 4 52 3 6 54
		f 4 72 78 -75 45
		mu 0 4 53 54 56 55
		f 4 73 30 -76 -79
		mu 0 4 54 6 9 56
		f 4 74 79 39 42
		mu 0 4 55 56 58 57
		f 4 75 33 36 -80
		mu 0 4 56 9 12 58;
	setAttr ".cd" -type "dataPolyComponent" Index_Data Edge 0 ;
	setAttr ".cvd" -type "dataPolyComponent" Index_Data Vertex 0 ;
	setAttr ".pd[0]" -type "dataPolyComponent" Index_Data UV 0 ;
	setAttr ".hfd" -type "dataPolyComponent" Index_Data Face 0 ;
	setAttr ".ndt" 0;
createNode transform -n "spill_ffdLattice";
	rename -uid "E84D70DE-433D-5BEE-F977-12ABFD8677A0";
	setAttr ".t" -type "double3" 20 0 0 ;
	setAttr ".s" -type "double3" 2 4 2 ;
createNode lattice -n "spill_ffdLatticeShape" -p "spill_ffdLattice";
	rename -uid "FB4A8B60-4B59-88AB-769F-74A5313FFE55";
	setAttr -k off ".v";
	setAttr ".td" 4;
	setAttr ".cc" -type "lattice" 2 4 2 16 -0.29499147184222174 -0.57310798802337048
		 -0.52091950676413323 0.53014806679197612 -0.62575283947845506 -0.61154146476760918 -0.29113945782866785
		 -0.16584219610655093 -0.4840875187820331 0.6299965712950083 0.039577351498239322
		 -0.52837580321128064 -0.65844605636390063 -0.081367092420512377 -0.35041477475388916 0.59636550127411458
		 0.14283956279912147 -0.48335728121041455 -0.47176218754889337 0.41299107552443198
		 -0.49082564364848158 0.68826774089029663 0.72109029415178783 -0.62020385294115465 -0.45832561397907501
		 -0.29785161272898009 0.46031413535453258 0.63613054937774416 -0.49614300410383971
		 0.53086469332823816 -0.48824670720641683 -0.40731423271395667 0.47006245619247167 0.55626394217223019
		 -0.16389010124105585 0.5060807362176597 -0.66382664389327561 0.1534131328976448 0.6125966352236889 0.4890181590160424
		 0.38741723043591697 0.59960894109014284 -0.47227906255987656 0.64213623768273775
		 0.30305470855246414 0.52975690324885738 0.72163351700674183 0.6699998916966029 ;
createNode transform -n "spill_ffdBase";
	rename -uid "299FE1F8-42DF-2362-D83D-A79673C5B50B";
	setAttr ".t" -type "double3" 20 0 0 ;
	setAttr ".s" -type "double3" 2 4 2 ;
createNode baseLattice -n "spill_ffdBaseShape" -p "spill_ffdBase";
	rename -uid "DA2D03AD-4416-45C9-F7F8-5480AD80C1C0";
	setAttr ".ihi" 0;
	setAttr -k off ".v";
createNode transform -n "spread";
	rename -uid "15E8C283-4891-C13E-2E57-65BD38B8D552";
	setAttr ".t" -type "double3" 25.6 1.5 0.3 ;
createNode mesh -n "spreadShape" -p "spread";
	rename -uid "B3BE893E-41D9-C53E-2442-0F83D5284D8F";
	setAttr -k off ".v";
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr ".ndt" 0;
createNode mesh -n "spreadShapeOrig" -p "spread";
	rename -uid "0F91D764-477B-8854-E8B7-E7AE9BA3E6E3";
	setAttr -k off ".v";
	setAttr ".io" yes;
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr -s 6 ".gtag";
	setAttr ".gtag[0].gtagnm" -type "string" "back";
	setAttr ".gtag[0].gtagcmp" -type "componentList" 1 "f[12:19]";
	setAttr ".gtag[1].gtagnm" -type "string" "bottom";
	setAttr ".gtag[1].gtagcmp" -type "componentList" 1 "f[20:23]";
	setAttr ".gtag[2].gtagnm" -type "string" "front";
	setAttr ".gtag[2].gtagcmp" -type "componentList" 1 "f[0:7]";
	setAttr ".gtag[3].gtagnm" -type "string" "left";
	setAttr ".gtag[3].gtagcmp" -type "componentList" 1 "f[32:39]";
	setAttr ".gtag[4].gtagnm" -type "string" "right";
	setAttr ".gtag[4].gtagcmp" -type "componentList" 1 "f[24:31]";
	setAttr ".gtag[5].gtagnm" -type "string" "top";
	setAttr ".gtag[5].gtagcmp" -type "componentList" 1 "f[8:11]";
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr -s 59 ".uvst[0].uvsp[0:58]" -type "float2" 0.33000001 0 0.49666667
		 0 0.66333336 0 0.33000001 0.0625 0.49666667 0.0625 0.66333336 0.0625 0.33000001 0.125
		 0.49666667 0.125 0.66333336 0.125 0.33000001 0.1875 0.49666667 0.1875 0.66333336
		 0.1875 0.33000001 0.25 0.49666667 0.25 0.66333336 0.25 0.33000001 0.375 0.49666667
		 0.375 0.66333336 0.375 0.33000001 0.5 0.49666667 0.5 0.66333336 0.5 0.33000001 0.5625
		 0.49666667 0.5625 0.66333336 0.5625 0.33000001 0.625 0.49666667 0.625 0.66333336
		 0.625 0.33000001 0.6875 0.49666667 0.6875 0.66333336 0.6875 0.33000001 0.75 0.49666667
		 0.75 0.66333336 0.75 0.33000001 0.875 0.49666667 0.875 0.66333336 0.875 0.33000001
		 1 0.49666667 1 0.66333336 1 1 0 0.875 0 1 0.0625 0.875 0.0625 1 0.125 0.875 0.125
		 1 0.1875 0.875 0.1875 1 0.25 0.875 0.25 0 0 0.125 0 0 0.0625 0.125 0.0625 0 0.125
		 0.125 0.125 0 0.1875 0.125 0.1875 0 0.25 0.125 0.25;
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr -s 42 ".vt[0:41]"  -1 -2 1 0 -2 1 1 -2 1 -1 -1 1 0 -1 1 1 -1 1
		 -1 0 1 0 0 1 1 0 1 -1 1 1 0 1 1 1 1 1 -1 2 1 0 2 1 1 2 1 -1 2 0 0 2 0 1 2 0 -1 2 -1
		 0 2 -1 1 2 -1 -1 1 -1 0 1 -1 1 1 -1 -1 0 -1 0 0 -1 1 0 -1 -1 -1 -1 0 -1 -1 1 -1 -1
		 -1 -2 -1 0 -2 -1 1 -2 -1 -1 -2 0 0 -2 0 1 -2 0 1 -1 0 1 0 0 1 1 0 -1 -1 0 -1 0 0
		 -1 1 0;
	setAttr -s 80 ".ed[0:79]"  0 1 0 1 2 0 3 4 1 4 5 1 6 7 1 7 8 1 9 10 1
		 10 11 1 12 13 0 13 14 0 15 16 1 16 17 1 18 19 0 19 20 0 21 22 1 22 23 1 24 25 1 25 26 1
		 27 28 1 28 29 1 30 31 0 31 32 0 33 34 1 34 35 1 0 3 0 1 4 1 2 5 0 3 6 0 4 7 1 5 8 0
		 6 9 0 7 10 1 8 11 0 9 12 0 10 13 1 11 14 0 12 15 0 13 16 1 14 17 0 15 18 0 16 19 1
		 17 20 0 18 21 0 19 22 1 20 23 0 21 24 0 22 25 1 23 26 0 24 27 0 25 28 1 26 29 0 27 30 0
		 28 31 1 29 32 0 30 33 0 31 34 1 32 35 0 33 0 0 34 1 1 35 2 0 29 36 1 36 5 1 26 37 1
		 37 8 1 23 38 1 38 11 1 35 36 1 36 37 1 37 38 1 38 17 1 27 39 1 39 3 1 24 40 1 40 6 1
		 21 41 1 41 9 1 33 39 1 39 40 1 40 41 1 41 15 1;
	setAttr -s 40 -ch 160 ".fc[0:39]" -type "polyFaces" 
		f 4 0 25 -3 -25
		mu 0 4 0 1 4 3
		f 4 1 26 -4 -26
		mu 0 4 1 2 5 4
		f 4 2 28 -5 -28
		mu 0 4 3 4 7 6
		f 4 3 29 -6 -29
		mu 0 4 4 5 8 7
		f 4 4 31 -7 -31
		mu 0 4 6 7 10 9
		f 4 5 32 -8 -32
		mu 0 4 7 8 11 10
		f 4 6 34 -9 -34
		mu 0 4 9 10 13 12
		f 4 7 35 -10 -35
		mu 0 4 10 11 14 13
		f 4 8 37 -11 -37
		mu 0 4 12 13 16 15
		f 4 9 38 -12 -38
		mu 0 4 13 14 17 16
		f 4 10 40 -13 -40
		mu 0 4 15 16 19 18
		f 4 11 41 -14 -41
		mu 0 4 16 17 20 19
		f 4 12 43 -15 -43
		mu 0 4 18 19 22 21
		f 4 13 44 -16 -44
		mu 0 4 19 20 23 22
		f 4 14 46 -17 -46
		mu 0 4 21 22 25 24
		f 4 15 47 -18 -47
		mu 0 4 22 23 26 25
		f 4 16 49 -19 -49
		mu 0 4 24 25 28 27
		f 4 17 50 -20 -50
		mu 0 4 25 26 29 28
		f 4 18 52 -21 -52
		mu 0 4 27 28 31 30
		f 4 19 53 -22 -53
		mu 0 4 28 29 32 31
		f 4 20 55 -23 -55
		mu 0 4 30 31 34 33
		f 4 21 56 -24 -56
		mu 0 4 31 32 35 34
		f 4 22 58 -1 -58
		mu 0 4 33 34 37 36
		f 4 23 59 -2 -59
		mu 0 4 34 35 38 37
		f 4 -57 -54 60 -67
		mu 0 4 40 39 41 42
		f 4 -60 66 61 -27
		mu 0 4 2 40 42 5
		f 4 -61 -51 62 -68
		mu 0 4 42 41 43 44
		f 4 -62 67 63 -30
		mu 0 4 5 42 44 8
		f 4 -63 -48 64 -69
		mu 0 4 44 43 45 46
		f 4 -64 68 65 -33
		mu 0 4 8 44 46 11
		f 4 -65 -45 -42 -70
		mu 0 4 46 45 47 48
		f 4 -66 69 -39 -36
		mu 0 4 11 46 48 14
		f 4 54 76 -71 51
		mu 0 4 49 50 52 51
		f 4 57 24 -72 -77
		mu 0 4 50 0 3 52
		f 4 70 77 -73 48
		mu 0 4 51 52 54 53
		f 4 71 27 -74 -78
		mu 0 4 52 3 6 54
		f 4 72 78 -75 45
		mu 0 4 53 54 56 55
		f 4 73 30 -76 -79
		mu 0 4 54 6 9 56
		f 4 74 79 39 42
		mu 0 4 55 56 58 57
		f 4 75 33 36 -80
		mu 0 4 56 9 12 58;
	setAttr ".cd" -type "dataPolyComponent" Index_Data Edge 0 ;
	setAttr ".cvd" -type "dataPolyComponent" Index_Data Vertex 0 ;
	setAttr ".pd[0]" -type "dataPolyComponent" Index_Data UV 0 ;
	setAttr ".hfd" -type "dataPolyComponent" Index_Data Face 0 ;
	setAttr ".ndt" 0;
createNode transform -n "spread_ffdLattice";
	rename -uid "4EF0F7C2-42F4-7B0E-04AD-0CA94C92E638";
	setAttr ".t" -type "double3" 25 0 0 ;
	setAttr ".s" -type "double3" 2 4 2 ;
createNode lattice -n "spread_ffdLatticeShape" -p "spread_ffdLattice";
	rename -uid "742339FA-4040-30DE-0D94-88927130CF4B";
	setAttr -k off ".v";
	setAttr ".td" 4;
	setAttr ".cc" -type "lattice" 2 4 2 16 -0.6814327820515742 -0.68918902280790961
		 -0.52894095586247825 0.41955807216940993 -0.65212766693303448 -0.59073721583115302 -0.41526392734505213
		 -0.024698658080089086 -0.30148678356061659 0.47022905090135103 -0.40762567625314788
		 -0.58425105542900468 -0.67851050103788135 0.35808308349520435 -0.26622760866680806 0.74254162206704966
		 0.31084819471545705 -0.26415202067646293 -0.50636961250455992 0.7449357273721432
		 -0.3337776652585262 0.63949871503394617 0.3852230487606545 -0.6852222203471614 -0.7137269501717558
		 -0.62968062077336506 0.28656038348633717 0.6110754175705928 -0.74025853597380342
		 0.52702512390416401 -0.67277668811565394 -0.058606725272568605 0.58012825759568543 0.56196353694593193
		 -0.1605355244349389 0.28214539629537594 -0.64020608459904016 0.39291873112615977
		 0.44912843735863595 0.30238979713641578 0.049448802838426509 0.26979409495703383 -0.66926697005956037
		 0.46576090899881939 0.50780252890217947 0.46112709063883056 0.70570690809180436 0.65948948989064082 ;
createNode transform -n "spread_ffdBase";
	rename -uid "38A2A9CE-4E31-66EA-BCEE-9E9008292BDA";
	setAttr ".t" -type "double3" 25 0 0 ;
	setAttr ".s" -type "double3" 2 4 2 ;
createNode baseLattice -n "spread_ffdBaseShape" -p "spread_ffdBase";
	rename -uid "34FF2057-4D29-FDCA-645B-EF8F8CE07DFF";
	setAttr ".ihi" 0;
	setAttr -k off ".v";
createNode transform -n "fade";
	rename -uid "94B9EC6E-49C9-5469-6C43-06B1EA8657B3";
	setAttr ".t" -type "double3" 30.5 1.8 0.4 ;
createNode mesh -n "fadeShape" -p "fade";
	rename -uid "92A0854D-4EE7-B2B5-5A78-19A9224FFAD0";
	setAttr -k off ".v";
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr ".ndt" 0;
createNode mesh -n "fadeShapeOrig" -p "fade";
	rename -uid "193B9CBD-4617-19F4-D27A-628BC3DA645F";
	setAttr -k off ".v";
	setAttr ".io" yes;
	setAttr ".vir" yes;
	setAttr ".vif" yes;
	setAttr -s 6 ".gtag";
	setAttr ".gtag[0].gtagnm" -type "string" "back";
	setAttr ".gtag[0].gtagcmp" -type "componentList" 1 "f[12:19]";
	setAttr ".gtag[1].gtagnm" -type "string" "bottom";
	setAttr ".gtag[1].gtagcmp" -type "componentList" 1 "f[20:23]";
	setAttr ".gtag[2].gtagnm" -type "string" "front";
	setAttr ".gtag[2].gtagcmp" -type "componentList" 1 "f[0:7]";
	setAttr ".gtag[3].gtagnm" -type "string" "left";
	setAttr ".gtag[3].gtagcmp" -type "componentList" 1 "f[32:39]";
	setAttr ".gtag[4].gtagnm" -type "string" "right";
	setAttr ".gtag[4].gtagcmp" -type "componentList" 1 "f[24:31]";
	setAttr ".gtag[5].gtagnm" -type "string" "top";
	setAttr ".gtag[5].gtagcmp" -type "componentList" 1 "f[8:11]";
	setAttr ".uvst[0].uvsn" -type "string" "map1";
	setAttr -s 59 ".uvst[0].uvsp[0:58]" -type "float2" 0.33000001 0 0.49666667
		 0 0.66333336 0 0.33000001 0.0625 0.49666667 0.0625 0.66333336 0.0625 0.33000001 0.125
		 0.49666667 0.125 0.66333336 0.125 0.33000001 0.1875 0.49666667 0.1875 0.66333336
		 0.1875 0.33000001 0.25 0.49666667 0.25 0.66333336 0.25 0.33000001 0.375 0.49666667
		 0.375 0.66333336 0.375 0.33000001 0.5 0.49666667 0.5 0.66333336 0.5 0.33000001 0.5625
		 0.49666667 0.5625 0.66333336 0.5625 0.33000001 0.625 0.49666667 0.625 0.66333336
		 0.625 0.33000001 0.6875 0.49666667 0.6875 0.66333336 0.6875 0.33000001 0.75 0.49666667
		 0.75 0.66333336 0.75 0.33000001 0.875 0.49666667 0.875 0.66333336 0.875 0.33000001
		 1 0.49666667 1 0.66333336 1 1 0 0.875 0 1 0.0625 0.875 0.0625 1 0.125 0.875 0.125
		 1 0.1875 0.875 0.1875 1 0.25 0.875 0.25 0 0 0.125 0 0 0.0625 0.125 0.0625 0 0.125
		 0.125 0.125 0 0.1875 0.125 0.1875 0 0.25 0.125 0.25;
	setAttr ".cuvs" -type "string" "map1";
	setAttr ".dcc" -type "string" "Diffuse";
	setAttr ".covm[0]"  0 1 1;
	setAttr ".cdvm[0]"  0 1 1;
	setAttr -s 42 ".vt[0:41]"  -1 -2 1 0 -2 1 1 -2 1 -1 -1 1 0 -1 1 1 -1 1
		 -1 0 1 0 0 1 1 0 1 -1 1 1 0 1 1 1 1 1 -1 2 1 0 2 1 1 2 1 -1 2 0 0 2 0 1 2 0 -1 2 -1
		 0 2 -1 1 2 -1 -1 1 -1 0 1 -1 1 1 -1 -1 0 -1 0 0 -1 1 0 -1 -1 -1 -1 0 -1 -1 1 -1 -1
		 -1 -2 -1 0 -2 -1 1 -2 -1 -1 -2 0 0 -2 0 1 -2 0 1 -1 0 1 0 0 1 1 0 -1 -1 0 -1 0 0
		 -1 1 0;
	setAttr -s 80 ".ed[0:79]"  0 1 0 1 2 0 3 4 1 4 5 1 6 7 1 7 8 1 9 10 1
		 10 11 1 12 13 0 13 14 0 15 16 1 16 17 1 18 19 0 19 20 0 21 22 1 22 23 1 24 25 1 25 26 1
		 27 28 1 28 29 1 30 31 0 31 32 0 33 34 1 34 35 1 0 3 0 1 4 1 2 5 0 3 6 0 4 7 1 5 8 0
		 6 9 0 7 10 1 8 11 0 9 12 0 10 13 1 11 14 0 12 15 0 13 16 1 14 17 0 15 18 0 16 19 1
		 17 20 0 18 21 0 19 22 1 20 23 0 21 24 0 22 25 1 23 26 0 24 27 0 25 28 1 26 29 0 27 30 0
		 28 31 1 29 32 0 30 33 0 31 34 1 32 35 0 33 0 0 34 1 1 35 2 0 29 36 1 36 5 1 26 37 1
		 37 8 1 23 38 1 38 11 1 35 36 1 36 37 1 37 38 1 38 17 1 27 39 1 39 3 1 24 40 1 40 6 1
		 21 41 1 41 9 1 33 39 1 39 40 1 40 41 1 41 15 1;
	setAttr -s 40 -ch 160 ".fc[0:39]" -type "polyFaces" 
		f 4 0 25 -3 -25
		mu 0 4 0 1 4 3
		f 4 1 26 -4 -26
		mu 0 4 1 2 5 4
		f 4 2 28 -5 -28
		mu 0 4 3 4 7 6
		f 4 3 29 -6 -29
		mu 0 4 4 5 8 7
		f 4 4 31 -7 -31
		mu 0 4 6 7 10 9
		f 4 5 32 -8 -32
		mu 0 4 7 8 11 10
		f 4 6 34 -9 -34
		mu 0 4 9 10 13 12
		f 4 7 35 -10 -35
		mu 0 4 10 11 14 13
		f 4 8 37 -11 -37
		mu 0 4 12 13 16 15
		f 4 9 38 -12 -38
		mu 0 4 13 14 17 16
		f 4 10 40 -13 -40
		mu 0 4 15 16 19 18
		f 4 11 41 -14 -41
		mu 0 4 16 17 20 19
		f 4 12 43 -15 -43
		mu 0 4 18 19 22 21
		f 4 13 44 -16 -44
		mu 0 4 19 20 23 22
		f 4 14 46 -17 -46
		mu 0 4 21 22 25 24
		f 4 15 47 -18 -47
		mu 0 4 22 23 26 25
		f 4 16 49 -19 -49
		mu 0 4 24 25 28 27
		f 4 17 50 -20 -50
		mu 0 4 25 26 29 28
		f 4 18 52 -21 -52
		mu 0 4 27 28 31 30
		f 4 19 53 -22 -53
		mu 0 4 28 29 32 31
		f 4 20 55 -23 -55
		mu 0 4 30 31 34 33
		f 4 21 56 -24 -56
		mu 0 4 31 32 35 34
		f 4 22 58 -1 -58
		mu 0 4 33 34 37 36
		f 4 23 59 -2 -59
		mu 0 4 34 35 38 37
		f 4 -57 -54 60 -67
		mu 0 4 40 39 41 42
		f 4 -60 66 61 -27
		mu 0 4 2 40 42 5
		f 4 -61 -51 62 -68
		mu 0 4 42 41 43 44
		f 4 -62 67 63 -30
		mu 0 4 5 42 44 8
		f 4 -63 -48 64 -69
		mu 0 4 44 43 45 46
		f 4 -64 68 65 -33
		mu 0 4 8 44 46 11
		f 4 -65 -45 -42 -70
		mu 0 4 46 45 47 48
		f 4 -66 69 -39 -36
		mu 0 4 11 46 48 14
		f 4 54 76 -71 51
		mu 0 4 49 50 52 51
		f 4 57 24 -72 -77
		mu 0 4 50 0 3 52
		f 4 70 77 -73 48
		mu 0 4 51 52 54 53
		f 4 71 27 -74 -78
		mu 0 4 52 3 6 54
		f 4 72 78 -75 45
		mu 0 4 53 54 56 55
		f 4 73 30 -76 -79
		mu 0 4 54 6 9 56
		f 4 74 79 39 42
		mu 0 4 55 56 58 57
		f 4 75 33 36 -80
		mu 0 4 56 9 12 58;
	setAttr ".cd" -type "dataPolyComponent" Index_Data Edge 0 ;
	setAttr ".cvd" -type "dataPolyComponent" Index_Data Vertex 0 ;
	setAttr ".pd[0]" -type "dataPolyComponent" Index_Data UV 0 ;
	setAttr ".hfd" -type "dataPolyComponent" Index_Data Face 0 ;
	setAttr ".ndt" 0;
createNode transform -n "fade_ffdLattice";
	rename -uid "022FF83F-4181-CAAE-7778-2FA6F7D5F7EC";
	setAttr ".t" -type "double3" 30 0 0 ;
	setAttr ".s" -type "double3" 2 4 2 ;
createNode lattice -n "fade_ffdLatticeShape" -p "fade_ffdLattice";
	rename -uid "CCE9FAD6-478E-1C21-29CA-B78DDB51208D";
	setAttr -k off ".v";
	setAttr ".td" 3;
	setAttr ".cc" -type "lattice" 2 3 2 12 -0.62069549260307921 -0.67531602629796095
		 -0.29041424574411434 0.4195758886423181 -0.47346794077098248 -0.28666535796438641 -0.72123674377952685
		 0.094102785674274048 -0.53734147960213874 0.36921808473067697 -0.19527426746035809
		 -0.66927545420119428 -0.34918570421430511 0.29187126311725903 -0.32188568181392557 0.40250269893961338
		 0.62974912749928058 -0.60501958263782085 -0.46470253730337308 -0.39979127672669107
		 0.29473110392340385 0.38392987333872708 -0.68538760005233557 0.51345751326358591 -0.71379295263840481
		 0.2191748545200814 0.56721975314827977 0.2751898586047663 -0.14911587561574996 0.40599620203923842 -0.71668873256276933
		 0.6813874845269231 0.47688676048646245 0.5000442999309197 0.33894994210646434 0.42350051106392944 ;
createNode transform -n "fade_ffdBase";
	rename -uid "53A56A45-4F72-22D8-597F-4EA81F12EC36";
	setAttr ".t" -type "double3" 30 0 0 ;
	setAttr ".s" -type "double3" 2 4 2 ;
createNode baseLattice -n "fade_ffdBaseShape" -p "fade_ffdBase";
	rename -uid "044E477C-4EBE-A32F-AA66-66ADEA31865A";
	setAttr ".ihi" 0;
	setAttr -k off ".v";
createNode lightLinker -s -n "lightLinker1";
	rename -uid "999A8878-4CA0-85D0-1566-3795B210B54D";
	setAttr -s 2 ".lnk";
	setAttr -s 2 ".slnk";
createNode displayLayerManager -n "layerManager";
	rename -uid "F7DD2526-4ECF-693D-29AF-FAB1C37774E1";
createNode displayLayer -n "defaultLayer";
	rename -uid "64B1CFD3-4E11-4D59-56EE-B09EF4AFB057";
	setAttr ".ufem" -type "stringArray" 0  ;
createNode renderLayerManager -n "renderLayerManager";
	rename -uid "F53B907A-468F-0553-3C71-68A0E0610C7F";
createNode renderLayer -n "defaultRenderLayer";
	rename -uid "8378AE79-493A-03DD-4A88-809BD660D085";
	setAttr ".g" yes;
createNode ffd -n "soft_ffd";
	rename -uid "C83CDA8F-4E45-72FF-D39C-CB8B866B53B8";
	setAttr ".lo" yes;
createNode animCurveTA -n "soft_ffdLattice_rotateZ";
	rename -uid "7665B298-4045-28B1-EB56-7F9DAD7A558A";
	setAttr ".tan" 18;
	setAttr ".wgt" no;
	setAttr -s 2 ".ktv[0:1]"  1 0 10 25;
createNode ffd -n "lean_ffd";
	rename -uid "C65364FE-466E-A49C-5759-D0B9D3D472FB";
createNode ffd -n "puff_ffd";
	rename -uid "2F6AE220-40BD-BF7E-EFBA-FDB181151137";
	setAttr ".en" 0.80000001192092896;
createNode ffd -n "wave_ffd";
	rename -uid "86204661-48D5-2C60-555A-14916428BAEF";
	setAttr ".lis" 3;
	setAttr ".lit" 3;
	setAttr ".liu" 3;
	setAttr ".lo" yes;
createNode ffd -n "spill_ffd";
	rename -uid "EAF6C2AC-4B68-B4D1-EF5B-6580DD9B1F19";
	setAttr ".lit" 3;
	setAttr ".ot" 1;
createNode ffd -n "spread_ffd";
	rename -uid "C99F750C-47A5-185A-3BD1-17A4C4631FB9";
	setAttr ".lit" 3;
	setAttr ".lo" yes;
	setAttr ".ot" 1;
createNode ffd -n "fade_ffd";
	rename -uid "E983C6AA-4509-2738-76D8-F2B771389579";
	setAttr ".ot" 2;
	setAttr ".ofd" 1.5;
createNode script -n "uiConfigurationScriptNode";
	rename -uid "C14BC8B5-4F52-3692-A1F3-0FB5CBA2E84E";
	setAttr ".b" -type "string" "// Maya Mel UI Configuration File.\n// No UI generated in batch mode.\n";
	setAttr ".st" 3;
createNode script -n "sceneConfigurationScriptNode";
	rename -uid "29340DE7-4B73-3A01-166E-2FAFEACC6FFC";
	setAttr ".b" -type "string" "playbackOptions -min 1 -max 120 -ast 1 -aet 200 ";
	setAttr ".st" 6;
select -ne :time1;
	setAttr ".o" 1;
	setAttr ".unw" 1;
select -ne :hardwareRenderingGlobals;
	setAttr ".otfna" -type "stringArray" 22 "NURBS Curves" "NURBS Surfaces" "Polygons" "Subdiv Surface" "Particles" "Particle Instance" "Fluids" "Strokes" "Image Planes" "UI" "Lights" "Cameras" "Locators" "Joints" "IK Handles" "Deformers" "Motion Trails" "Components" "Hair Systems" "Follicles" "Misc. UI" "Ornaments"  ;
	setAttr ".otfva" -type "Int32Array" 22 0 1 1 1 1 1
		 1 1 1 0 0 0 0 0 0 0 0 0
		 0 0 0 0 ;
	setAttr ".fprt" yes;
	setAttr ".rtfm" 1;
select -ne :renderPartition;
	setAttr -s 2 ".st";
select -ne :renderGlobalsList1;
select -ne :defaultShaderList1;
	setAttr -s 5 ".s";
select -ne :postProcessList1;
	setAttr -s 2 ".p";
select -ne :defaultRenderingList1;
select -ne :standardSurface1;
	setAttr ".bc" -type "float3" 0.40000001 0.40000001 0.40000001 ;
	setAttr ".sr" 0.5;
select -ne :initialShadingGroup;
	setAttr -s 7 ".dsm";
	setAttr ".ro" yes;
select -ne :initialParticleSE;
	setAttr ".ro" yes;
select -ne :defaultRenderGlobals;
	addAttr -ci true -h true -sn "dss" -ln "defaultSurfaceShader" -dt "string";
	setAttr ".dss" -type "string" "standardSurface1";
select -ne :defaultResolution;
	setAttr ".pa" 1;
select -ne :defaultColorMgtGlobals;
	setAttr ".cfe" yes;
	setAttr ".cfp" -type "string" "<MAYA_RESOURCES>/OCIO-configs/Maya2022-default/config.ocio";
	setAttr ".vtn" -type "string" "ACES 1.0 SDR-video (sRGB)";
	setAttr ".vn" -type "string" "ACES 1.0 SDR-video";
	setAttr ".dn" -type "string" "sRGB";
	setAttr ".wsn" -type "string" "ACEScg";
	setAttr ".otn" -type "string" "ACES 1.0 SDR-video (sRGB)";
	setAttr ".potn" -type "string" "ACES 1.0 SDR-video (sRGB)";
select -ne :hardwareRenderGlobals;
	setAttr ".ctrs" 256;
	setAttr ".btrs" 512;
connectAttr "soft_ffd.og[0]" "softShape.i";
connectAttr "soft_ffdLattice_rotateZ.o" "soft_ffdLattice.rz";
connectAttr "lean_ffd.og[0]" "leanShape.i";
connectAttr "puff_ffd.og[0]" "puffShape.i";
connectAttr "wave_ffd.og[0]" "waveShape.i";
connectAttr "spill_ffd.og[0]" "spillShape.i";
connectAttr "spread_ffd.og[0]" "spreadShape.i";
connectAttr "fade_ffd.og[0]" "fadeShape.i";
relationship "link" ":lightLinker1" ":initialShadingGroup.message" ":defaultLightSet.message";
relationship "link" ":lightLinker1" ":initialParticleSE.message" ":defaultLightSet.message";
relationship "shadowLink" ":lightLinker1" ":initialShadingGroup.message" ":defaultLightSet.message";
relationship "shadowLink" ":lightLinker1" ":initialParticleSE.message" ":defaultLightSet.message";
connectAttr "layerManager.dli[0]" "defaultLayer.id";
connectAttr "renderLayerManager.rlmi[0]" "defaultRenderLayer.rlid";
connectAttr "softShapeOrig.w" "soft_ffd.ip[0].ig";
connectAttr "softShapeOrig.o" "soft_ffd.orggeom[0]";
connectAttr "soft_ffdLatticeShape.wm" "soft_ffd.dlm";
connectAttr "soft_ffdLatticeShape.lo" "soft_ffd.dlp";
connectAttr "soft_ffdBaseShape.wm" "soft_ffd.blm";
connectAttr "leanShapeOrig.w" "lean_ffd.ip[0].ig";
connectAttr "leanShapeOrig.o" "lean_ffd.orggeom[0]";
connectAttr "lean_ffdLatticeShape.wm" "lean_ffd.dlm";
connectAttr "lean_ffdLatticeShape.lo" "lean_ffd.dlp";
connectAttr "lean_ffdBaseShape.wm" "lean_ffd.blm";
connectAttr "puffShapeOrig.w" "puff_ffd.ip[0].ig";
connectAttr "puffShapeOrig.o" "puff_ffd.orggeom[0]";
connectAttr "puff_ffdLatticeShape.wm" "puff_ffd.dlm";
connectAttr "puff_ffdLatticeShape.lo" "puff_ffd.dlp";
connectAttr "puff_ffdBaseShape.wm" "puff_ffd.blm";
connectAttr "waveShapeOrig.w" "wave_ffd.ip[0].ig";
connectAttr "waveShapeOrig.o" "wave_ffd.orggeom[0]";
connectAttr "wave_ffdLatticeShape.wm" "wave_ffd.dlm";
connectAttr "wave_ffdLatticeShape.lo" "wave_ffd.dlp";
connectAttr "wave_ffdBaseShape.wm" "wave_ffd.blm";
connectAttr "spillShapeOrig.w" "spill_ffd.ip[0].ig";
connectAttr "spillShapeOrig.o" "spill_ffd.orggeom[0]";
connectAttr "spill_ffdLatticeShape.wm" "spill_ffd.dlm";
connectAttr "spill_ffdLatticeShape.lo" "spill_ffd.dlp";
connectAttr "spill_ffdBaseShape.wm" "spill_ffd.blm";
connectAttr "spreadShapeOrig.w" "spread_ffd.ip[0].ig";
connectAttr "spreadShapeOrig.o" "spread_ffd.orggeom[0]";
connectAttr "spread_ffdLatticeShape.wm" "spread_ffd.dlm";
connectAttr "spread_ffdLatticeShape.lo" "spread_ffd.dlp";
connectAttr "spread_ffdBaseShape.wm" "spread_ffd.blm";
connectAttr "fadeShapeOrig.w" "fade_ffd.ip[0].ig";
connectAttr "fadeShapeOrig.o" "fade_ffd.orggeom[0]";
connectAttr "fade_ffdLatticeShape.wm" "fade_ffd.dlm";
connectAttr "fade_ffdLatticeShape.lo" "fade_ffd.dlp";
connectAttr "fade_ffdBaseShape.wm" "fade_ffd.blm";
connectAttr "defaultRenderLayer.msg" ":defaultRenderingList1.r" -na;
connectAttr "softShape.iog" ":initialShadingGroup.dsm" -na;
connectAttr "leanShape.iog" ":initialShadingGroup.dsm" -na;
connectAttr "puffShape.iog" ":initialShadingGroup.dsm" -na;
connectAttr "waveShape.iog" ":initialShadingGroup.dsm" -na;
connectAttr "spillShape.iog" ":initialShadingGroup.dsm" -na;
connectAttr "spreadShape.iog" ":initialShadingGroup.dsm" -na;
connectAttr "fadeShape.iog" ":initialShadingGroup.dsm" -na;
// End of ma_lattice.ma
