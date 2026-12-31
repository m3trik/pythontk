//Maya ASCII 2025ff03 scene
//Name: ma_layer.ma
//Codeset: UTF-8
requires maya "2025ff03";
currentUnit -l centimeter -a degree -t film;
createNode transform -n "a";
createNode mesh -n "aShape" -p "a";
createNode transform -n "b";
	setAttr ".t" -type "double3" 2 0 0 ;
createNode mesh -n "bShape" -p "b";
createNode displayLayerManager -n "layerManager";
	setAttr -s 2 ".dli[1]"  1;
	setAttr -s 2 ".dli";
createNode displayLayer -n "defaultLayer";
	setAttr ".ufem" -type "stringArray" 0  ;
createNode displayLayer -n "odd_layer";
	setAttr ".dt" 2;
	setAttr ".v" no;
	setAttr ".c" 13;
	setAttr ".ufem" -type "stringArray" 0  ;
	setAttr ".do" 1;
createNode objectSet -n "my_set";
	setAttr ".ihi" 0;
	addAttr -ci true -k true -sn "disableInViewports" -ln "disableInViewports" -at "bool";
	setAttr -k on ".disableInViewports" yes;
connectAttr "odd_layer.di" "a.do";
connectAttr "odd_layer.di" "aShape.do";
connectAttr "odd_layer.di" "b.do";
connectAttr "odd_layer.di" "bShape.do";
connectAttr "layerManager.dli[0]" "defaultLayer.id";
connectAttr "layerManager.dli[1]" "odd_layer.id";
connectAttr "a.iog" "my_set.dsm" -na;
// End of ma_layer.ma
