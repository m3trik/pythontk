# !/usr/bin/python
# coding=utf-8
"""The joints an IK handle leads, and the handle, as Maya stands them (``MaIk``).

:data:`SCENE` was made in Maya 2025 and :data:`STANDS` read off it there. Of what a solver
sets the scene says nothing, so each number here is worked out.
"""

import gzip
import json
import math
import os
import types
import unittest
from unittest import mock

from pythontk import KeyCurve, MaEval, MaIk, MaText, MaUnread
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene

#: Three spline chains (``rolled``: rolled, twisted, its joints preferring other angles;
#: ``loose``: its root off its curve; ``far``: its curve out of its reach) and three bent
#: ones (``part``: a quarter of its solve, one channel of its first joint keyed; ``off``:
#: none of it; ``lone``: none of a single chain's; ``kept``: none, its handle's snap off).
SCENE = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l centimeter -a degree -t film;
createNode joint -n "rolled0";
    setAttr ".jo" -type "double3" -2.98000912 -8.98487693 18.4349488 ;
    setAttr ".pa" -type "double3" 10 -5 4 ;
createNode joint -n "rolled1" -p "rolled0";
    setAttr ".t" -type "double3" 3.20156212 0 0 ;
    setAttr ".jo" -type "double3" 2.72562539 -8.55185669 -35.9529884 ;
    setAttr ".pa" -type "double3" -8 6 11 ;
createNode joint -n "rolled2" -p "rolled1";
    setAttr ".t" -type "double3" 3.31662479 0 0 ;
    setAttr ".jo" -type "double3" -9.38948905 26.3899666 -2.85844451 ;
    setAttr ".pa" -type "double3" 3 7 -5 ;
createNode joint -n "rolled3" -p "rolled2";
    setAttr ".t" -type "double3" 3.20156212 0 0 ;
    setAttr ".jo" -type "double3" 0 -9.46232221 18.2007603 ;
createNode ikEffector -n "rolled_end" -p "rolled2";
createNode ikHandle -n "rolled_handle";
    setAttr ".rol" 30;
    setAttr ".twi" 70;
    setAttr ".roc" yes;
createNode transform -n "rolled_rider" -p "rolled_handle";
    setAttr ".t" -type "double3" 0 1 0 ;
createNode transform -n "rolled_curve";
    setAttr ".r" -type "double3" 25 60 0 ;
createNode nurbsCurve -n "rolled_curveShape" -p "rolled_curve";
    setAttr ".cc" -type "nurbsCurve" 
        3 1 0 no 3
        6 0 0 0 9.71974903 9.71974903 9.71974903
        4
        0 0 0
        3.52192048 1.75701067 0.324916482
        5.49642382 0.013585187 2.05749802
        9 -1 1
        ;
createNode joint -n "loose0";
    setAttr ".jo" -type "double3" -2.98000912 -8.98487693 18.4349488 ;
createNode joint -n "loose1" -p "loose0";
    setAttr ".t" -type "double3" 3.20156212 0 0 ;
    setAttr ".jo" -type "double3" 2.72562539 -8.55185669 -35.9529884 ;
createNode joint -n "loose2" -p "loose1";
    setAttr ".t" -type "double3" 3.31662479 0 0 ;
    setAttr ".jo" -type "double3" -9.38948905 26.3899666 -2.85844451 ;
createNode joint -n "loose3" -p "loose2";
    setAttr ".t" -type "double3" 3.20156212 0 0 ;
    setAttr ".jo" -type "double3" 0 -9.46232221 18.2007603 ;
createNode ikEffector -n "loose_end" -p "loose2";
createNode ikHandle -n "loose_handle";
createNode transform -n "loose_rider" -p "loose_handle";
    setAttr ".t" -type "double3" 0 1 0 ;
createNode transform -n "loose_curve";
    setAttr ".t" -type "double3" 0.5 0.7 -0.4 ;
    setAttr ".r" -type "double3" 10 40 0 ;
createNode nurbsCurve -n "loose_curveShape" -p "loose_curve";
    setAttr ".cc" -type "nurbsCurve" 
        3 1 0 no 3
        6 0 0 0 9.71974903 9.71974903 9.71974903
        4
        0 0 0
        3.52192048 1.75701067 0.324916482
        5.49642382 0.013585187 2.05749802
        9 -1 1
        ;
createNode joint -n "far0";
    setAttr ".jo" -type "double3" -2.98000912 -8.98487693 18.4349488 ;
createNode joint -n "far1" -p "far0";
    setAttr ".t" -type "double3" 3.20156212 0 0 ;
    setAttr ".jo" -type "double3" 2.72562539 -8.55185669 -35.9529884 ;
createNode joint -n "far2" -p "far1";
    setAttr ".t" -type "double3" 3.31662479 0 0 ;
    setAttr ".jo" -type "double3" -9.38948905 26.3899666 -2.85844451 ;
createNode joint -n "far3" -p "far2";
    setAttr ".t" -type "double3" 3.20156212 0 0 ;
    setAttr ".jo" -type "double3" 0 -9.46232221 18.2007603 ;
createNode ikEffector -n "far_end" -p "far2";
createNode ikHandle -n "far_handle";
createNode transform -n "far_rider" -p "far_handle";
    setAttr ".t" -type "double3" 0 1 0 ;
createNode transform -n "far_curve";
    setAttr ".t" -type "double3" 0 25 6 ;
createNode nurbsCurve -n "far_curveShape" -p "far_curve";
    setAttr ".cc" -type "nurbsCurve" 
        3 1 0 no 3
        6 0 0 0 9.71974903 9.71974903 9.71974903
        4
        0 0 0
        3.52192048 1.75701067 0.324916482
        5.49642382 0.013585187 2.05749802
        9 -1 1
        ;
createNode joint -n "part0";
    setAttr ".jo" -type "double3" 0 0 11.3099325 ;
createNode joint -n "part1" -p "part0";
    setAttr ".t" -type "double3" 5.09901951 0 0 ;
    setAttr ".jo" -type "double3" 0 0 -22.6198649 ;
createNode joint -n "part2" -p "part1";
    setAttr ".t" -type "double3" 5.09901951 0 0 ;
    setAttr ".jo" -type "double3" 0 0 11.3099325 ;
createNode ikEffector -n "part_end" -p "part1";
createNode ikHandle -n "part_handle";
    setAttr ".pv" -type "double3" 0 2 0 ;
    setAttr ".twi" 35;
    setAttr ".roc" yes;
    setAttr ".ikb" 0.25;
createNode transform -n "part_rider" -p "part_handle";
    setAttr ".t" -type "double3" 0 1 0 ;
createNode joint -n "off0";
    setAttr ".jo" -type "double3" 0 0 11.3099325 ;
createNode joint -n "off1" -p "off0";
    setAttr ".t" -type "double3" 5.09901951 0 0 ;
    setAttr ".jo" -type "double3" 0 0 -22.6198649 ;
createNode joint -n "off2" -p "off1";
    setAttr ".t" -type "double3" 5.09901951 0 0 ;
    setAttr ".jo" -type "double3" 0 0 11.3099325 ;
createNode ikEffector -n "off_end" -p "off1";
createNode transform -n "turned";
    setAttr ".t" -type "double3" 3 4 5 ;
    setAttr ".r" -type "double3" 0 30 10 ;
createNode ikHandle -n "off_handle" -p "turned";
    setAttr ".t" -type "double3" 10 0 0 ;
    setAttr ".r" -type "double3" 0 40 0 ;
    setAttr ".rp" -type "double3" 1 2 0 ;
    setAttr ".pv" -type "double3" 0 2 0 ;
    setAttr ".roc" yes;
    setAttr ".ikb" 0;
createNode transform -n "off_rider" -p "off_handle";
    setAttr ".t" -type "double3" 0 1 0 ;
createNode joint -n "lone0";
    setAttr ".jo" -type "double3" 0 0 11.3099325 ;
createNode joint -n "lone1" -p "lone0";
    setAttr ".t" -type "double3" 5.09901951 0 0 ;
    setAttr ".jo" -type "double3" 0 0 -22.6198649 ;
createNode joint -n "lone2" -p "lone1";
    setAttr ".t" -type "double3" 5.09901951 0 0 ;
    setAttr ".jo" -type "double3" 0 0 11.3099325 ;
createNode ikEffector -n "lone_end" -p "lone1";
createNode ikHandle -n "lone_handle";
    setAttr ".t" -type "double3" 5.93939948 6.42981191 -4.88264964 ;
    setAttr ".r" -type "double3" 25.1341449 37.9916213 54.3829502 ;
    setAttr ".roc" yes;
    setAttr ".ikb" 0;
createNode transform -n "lone_rider" -p "lone_handle";
    setAttr ".t" -type "double3" 0 1 0 ;
createNode joint -n "kept0";
    setAttr ".jo" -type "double3" 0 0 11.3099325 ;
createNode joint -n "kept1" -p "kept0";
    setAttr ".t" -type "double3" 5.09901951 0 0 ;
    setAttr ".jo" -type "double3" 0 0 -22.6198649 ;
createNode joint -n "kept2" -p "kept1";
    setAttr ".t" -type "double3" 5.09901951 0 0 ;
    setAttr ".jo" -type "double3" 0 0 11.3099325 ;
createNode ikEffector -n "kept_end" -p "kept1";
createNode ikHandle -n "kept_handle";
    setAttr ".t" -type "double3" 10 3 0 ;
    setAttr ".hsh" no;
    setAttr ".pv" -type "double3" 0 2 0 ;
    setAttr ".roc" yes;
    setAttr ".ikb" 0;
createNode transform -n "kept_rider" -p "kept_handle";
    setAttr ".t" -type "double3" 0 1 0 ;
createNode ikSCsolver -n "ikSCsolver";
createNode ikRPsolver -n "ikRPsolver";
createNode ikSplineSolver -n "ikSplineSolver";
createNode animCurveTA -n "part0_rotateZ";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 40;
createNode animCurveTL -n "part_handle_translateX";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 8;
createNode animCurveTL -n "part_handle_translateY";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 2;
createNode animCurveTL -n "part_handle_translateZ";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 3;
createNode animCurveTA -n "off0_rotateX";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 10;
createNode animCurveTA -n "off0_rotateY";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 20;
createNode animCurveTA -n "off0_rotateZ";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr -s 2 ".ktv[0:1]"  1 30 2 31;
createNode animCurveTA -n "off1_rotateX";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 10;
createNode animCurveTA -n "off1_rotateY";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 20;
createNode animCurveTA -n "off1_rotateZ";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 30;
createNode animCurveTA -n "lone0_rotateX";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 10;
createNode animCurveTA -n "lone0_rotateY";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 20;
createNode animCurveTA -n "lone0_rotateZ";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr -s 2 ".ktv[0:1]"  1 30 2 31;
createNode animCurveTA -n "lone1_rotateX";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 10;
createNode animCurveTA -n "lone1_rotateY";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 20;
createNode animCurveTA -n "lone1_rotateZ";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 30;
createNode animCurveTA -n "kept0_rotateX";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 10;
createNode animCurveTA -n "kept0_rotateY";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 20;
createNode animCurveTA -n "kept0_rotateZ";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 30;
createNode animCurveTA -n "kept1_rotateX";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 10;
createNode animCurveTA -n "kept1_rotateY";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 20;
createNode animCurveTA -n "kept1_rotateZ";
    setAttr ".tan" 18;
    setAttr ".wgt" no;
    setAttr ".ktv[0]"  1 30;
connectAttr "rolled0.s" "rolled1.is";
connectAttr "rolled1.s" "rolled2.is";
connectAttr "rolled2.s" "rolled3.is";
connectAttr "rolled3.tx" "rolled_end.tx";
connectAttr "rolled3.ty" "rolled_end.ty";
connectAttr "rolled3.tz" "rolled_end.tz";
connectAttr "rolled3.opm" "rolled_end.opm";
connectAttr "rolled0.msg" "rolled_handle.hsj";
connectAttr "rolled_end.hp" "rolled_handle.hee";
connectAttr "ikSplineSolver.msg" "rolled_handle.hsv";
connectAttr "rolled_curveShape.ws" "rolled_handle.ic";
connectAttr "loose0.s" "loose1.is";
connectAttr "loose1.s" "loose2.is";
connectAttr "loose2.s" "loose3.is";
connectAttr "loose3.tx" "loose_end.tx";
connectAttr "loose3.ty" "loose_end.ty";
connectAttr "loose3.tz" "loose_end.tz";
connectAttr "loose3.opm" "loose_end.opm";
connectAttr "loose0.msg" "loose_handle.hsj";
connectAttr "loose_end.hp" "loose_handle.hee";
connectAttr "ikSplineSolver.msg" "loose_handle.hsv";
connectAttr "loose_curveShape.ws" "loose_handle.ic";
connectAttr "far0.s" "far1.is";
connectAttr "far1.s" "far2.is";
connectAttr "far2.s" "far3.is";
connectAttr "far3.tx" "far_end.tx";
connectAttr "far3.ty" "far_end.ty";
connectAttr "far3.tz" "far_end.tz";
connectAttr "far3.opm" "far_end.opm";
connectAttr "far0.msg" "far_handle.hsj";
connectAttr "far_end.hp" "far_handle.hee";
connectAttr "ikSplineSolver.msg" "far_handle.hsv";
connectAttr "far_curveShape.ws" "far_handle.ic";
connectAttr "part0_rotateZ.o" "part0.rz";
connectAttr "part0.s" "part1.is";
connectAttr "part1.s" "part2.is";
connectAttr "part2.tx" "part_end.tx";
connectAttr "part2.ty" "part_end.ty";
connectAttr "part2.tz" "part_end.tz";
connectAttr "part2.opm" "part_end.opm";
connectAttr "part0.msg" "part_handle.hsj";
connectAttr "part_end.hp" "part_handle.hee";
connectAttr "ikRPsolver.msg" "part_handle.hsv";
connectAttr "part_handle_translateX.o" "part_handle.tx";
connectAttr "part_handle_translateY.o" "part_handle.ty";
connectAttr "part_handle_translateZ.o" "part_handle.tz";
connectAttr "off0_rotateX.o" "off0.rx";
connectAttr "off0_rotateY.o" "off0.ry";
connectAttr "off0_rotateZ.o" "off0.rz";
connectAttr "off0.s" "off1.is";
connectAttr "off1_rotateX.o" "off1.rx";
connectAttr "off1_rotateY.o" "off1.ry";
connectAttr "off1_rotateZ.o" "off1.rz";
connectAttr "off1.s" "off2.is";
connectAttr "off2.tx" "off_end.tx";
connectAttr "off2.ty" "off_end.ty";
connectAttr "off2.tz" "off_end.tz";
connectAttr "off2.opm" "off_end.opm";
connectAttr "off0.msg" "off_handle.hsj";
connectAttr "off_end.hp" "off_handle.hee";
connectAttr "ikRPsolver.msg" "off_handle.hsv";
connectAttr "lone0_rotateX.o" "lone0.rx";
connectAttr "lone0_rotateY.o" "lone0.ry";
connectAttr "lone0_rotateZ.o" "lone0.rz";
connectAttr "lone0.s" "lone1.is";
connectAttr "lone1_rotateX.o" "lone1.rx";
connectAttr "lone1_rotateY.o" "lone1.ry";
connectAttr "lone1_rotateZ.o" "lone1.rz";
connectAttr "lone1.s" "lone2.is";
connectAttr "lone2.tx" "lone_end.tx";
connectAttr "lone2.ty" "lone_end.ty";
connectAttr "lone2.tz" "lone_end.tz";
connectAttr "lone2.opm" "lone_end.opm";
connectAttr "lone0.msg" "lone_handle.hsj";
connectAttr "lone_end.hp" "lone_handle.hee";
connectAttr "ikSCsolver.msg" "lone_handle.hsv";
connectAttr "kept0_rotateX.o" "kept0.rx";
connectAttr "kept0_rotateY.o" "kept0.ry";
connectAttr "kept0_rotateZ.o" "kept0.rz";
connectAttr "kept0.s" "kept1.is";
connectAttr "kept1_rotateX.o" "kept1.rx";
connectAttr "kept1_rotateY.o" "kept1.ry";
connectAttr "kept1_rotateZ.o" "kept1.rz";
connectAttr "kept1.s" "kept2.is";
connectAttr "kept2.tx" "kept_end.tx";
connectAttr "kept2.ty" "kept_end.ty";
connectAttr "kept2.tz" "kept_end.tz";
connectAttr "kept2.opm" "kept_end.opm";
connectAttr "kept0.msg" "kept_handle.hsj";
connectAttr "kept_end.hp" "kept_handle.hee";
connectAttr "ikRPsolver.msg" "kept_handle.hsv";
"""

#: The axes and the place of each node in the world.
STANDS = {
    "far0": (0, 0.9724, 0.2334, -0.9456, 0.0759, -0.3164, -0.3253, -0.2207, 0.9195, 0, 0, 0),
    "far1": (0, 0.9724, 0.2334, -0.9453, 0.0761, -0.3172, -0.3262, -0.2206, 0.9192, 0, 3.1132, 0.7472),
    "far2": (0, 0.9724, 0.2334, -0.8849, 0.1087, -0.4529, -0.4658, -0.2065, 0.8605, 0, 6.3382, 1.5212),
    "far3": (-0.3492, 0.9107, 0.2206, -0.8406, -0.2005, -0.5031, -0.414, -0.3612, 0.8356, 0, 9.4514, 2.2683),
    "far_handle": (0, 0.9724, 0.2334, -0.8849, 0.1087, -0.4529, -0.4658, -0.2065, 0.8605, 0, 9.4514, 2.2683),
    "far_rider": (0, 0.9724, 0.2334, -0.8849, 0.1087, -0.4529, -0.4658, -0.2065, 0.8605, -0.8849, 9.5601, 1.8154),
    "kept_handle": (1, 0, 0, 0, 1, 0, 0, 0, 1, 10, 3, 0),
    "lone0": (0.7058, 0.6203, -0.342, -0.6055, 0.7789, 0.1632, 0.3676, 0.0919, 0.9254, 0, 0, 0),
    "lone1": (0.459, 0.6407, -0.6156, -0.5837, 0.7398, 0.3347, 0.6698, 0.2057, 0.7135, 3.5991, 3.163, -1.744),
    "lone2": (0.3356, 0.7733, -0.538, -0.6624, 0.5998, 0.449, 0.6698, 0.2057, 0.7135, 5.9394, 6.4298, -4.8826),
    "loose0": (0.7916, 0.4151, -0.4485, -0.4745, 0.8799, -0.0232, 0.385, 0.2312, 0.8935, 0, 0, 0),
    "loose1": (0.8764, -0.1728, -0.4495, 0.0731, 0.9703, -0.2305, 0.476, 0.1691, 0.863, 2.5343, 1.3289, -1.4359),
    "loose2": (0.6704, -0.3326, -0.6632, 0.0424, 0.9096, -0.4133, 0.7408, 0.2489, 0.6239, 5.441, 0.7558, -2.9266),
    "loose3": (0.7631, 0.0095, -0.6462, -0.1691, 0.968, -0.1855, 0.6238, 0.2508, 0.7402, 7.5874, -0.3092, -5.05),
    "loose_handle": (0.6704, -0.3326, -0.6632, 0.0424, 0.9096, -0.4133, 0.7408, 0.2489, 0.6239, 7.5874, -0.3092, -5.05),
    "loose_rider": (0.6704, -0.3326, -0.6632, 0.0424, 0.9096, -0.4133, 0.7408, 0.2489, 0.6239, 7.6299, 0.6004, -5.4633),
    "off0": (0.7058, 0.6203, -0.342, -0.6055, 0.7789, 0.1632, 0.3676, 0.0919, 0.9254, 0, 0, 0),
    "off1": (0.459, 0.6407, -0.6156, -0.5837, 0.7398, 0.3347, 0.6698, 0.2057, 0.7135, 3.5991, 3.163, -1.744),
    "off2": (0.3356, 0.7733, -0.538, -0.6624, 0.5998, 0.449, 0.6698, 0.2057, 0.7135, 5.9394, 6.4298, -4.8826),
    "part0": (0.545, 0.646, 0.5344, -0.8295, 0.5083, 0.2315, -0.1221, -0.5695, 0.8129, 0, 0, 0),
    "part1": (0.9894, -0.1351, 0.0539, 0.0791, 0.8108, 0.5799, -0.1221, -0.5695, 0.8129, 2.779, 3.2942, 2.725),
    "part2": (0.9857, 0.0266, 0.1666, -0.1165, 0.8216, 0.5581, -0.1221, -0.5695, 0.8129, 7.8238, 2.6055, 3),
    "part_handle": (1, 0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 3),
    "part_rider": (1, 0, 0, 0, 1, 0, 0, 0, 1, 8, 3, 3),
    "rolled0": (0.7138, 0.1303, -0.6881, 0.1154, 0.9472, 0.2991, 0.6907, -0.2929, 0.6611, 0, 0, 0),
    "rolled1": (0.5553, -0.2972, -0.7767, 0.7706, 0.535, 0.3462, 0.3127, -0.7908, 0.5261, 2.2854, 0.4172, -2.203),
    "rolled2": (0.2574, -0.2462, -0.9344, 0.9659, 0.0916, 0.2419, 0.0261, -0.9649, 0.2614, 4.1271, -0.5685, -4.7791),
    "rolled3": (0.5431, -0.361, -0.7581, 0.8372, 0.164, 0.5217, -0.0641, -0.918, 0.3913, 4.9512, -1.3566, -7.7707),
    "rolled_handle": (0.2574, -0.2462, -0.9344, 0.9659, 0.0916, 0.2419, 0.0261, -0.9649, 0.2614, 4.9512, -1.3566, -7.7707),
    "rolled_rider": (0.2574, -0.2462, -0.9344, 0.9659, 0.0916, 0.2419, 0.0261, -0.9649, 0.2614, 5.9171, -1.2649, -7.5288),
}


#: Chains a rotate plane handle bends, read off Maya 2025: each joint past the first
#: (``(length to it, jointOrient, preferredAngle, rotateOrder)``), the angles the first
#: prefers, the goal, and where each joint between the ends stands. The pole is (1, 5, 2).
BENDS = (
    (((10, (-23.5, -22.2, 4.7), (0, 0, 0), 4), (10, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (9.627, 8.0225, 9.9479), (2.0257, 9.1285, 3.545)),
    (((10, (-50, -35, 20), (0, 0, 0), 0), (10, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (11.7329, 9.7774, 12.124), (4.8204, 6.7807, 5.5485)),
    (((10, (-50, -35, 20), (0, 0, 0), 0), (10, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (7.8219, 6.5183, 8.0827), (0.5219, 9.7693, 2.071)),
    (((10, (-50, -35, 20), (12, -20, 15), 0), (10, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (11.7329, 9.7774, 12.124), (4.7831, 6.7711, 5.5924)),
    (((10, (-50, -35, 20), (12, -20, 15), 0), (10, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (5.4152, 4.5127, 5.5957), (-1.683, 9.8111, 0.9543)),
    (((10, (-50, -35, 20), (12, -20, 15), 3), (10, (0, 0, 0), (0, 0, 0), 0)), (10, 20, -30), (9.627, 8.0225, 9.9479), (1.9248, 9.1039, 3.6624)),
    (((10, (0, 0, 0), (0, 0, 30), 0), (10, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (7.8219, 6.5183, 8.0827), (0.212, 9.6984, 2.4281)),
    (((10, (0, 0, 0), (0, 0, 30), 0), (10, (0, 0, 0), (0, 0, 10), 0), (10, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (12.6354, 10.5295, 13.0566), (-1.6662, 9.821, 0.8788), (5.0005, 13.5355, 7.3407)),
    (((10, (0, 0, 0), (0, 0, 30), 0), (10, (0, 0, 0), (0, 0, -10), 0), (10, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (15.343, 12.7859, 15.8545), (0.597, 9.6018, 2.7291), (8.0151, 11.0073, 9.2864)),
    (((10, (-50, -35, 20), (0, 0, 0), 0), (10, (0, 0, 0), (0, 0, 10), 0), (10, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (12.6354, 10.5295, 13.0566), (-1.8293, 9.831, 0.0767), (6.3053, 12.0285, 5.4617)),
    (((10, (-50, -35, 20), (12, -20, 15), 0), (14, (30, 20, -15), (5, 8, -9), 0), (7, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (15.8545, 13.212, 16.3829), (1.2927, 9.311, 3.4109), (11.3491, 8.9446, 13.144)),
    (((10, (0, 0, 0), (0, 0, 30), 0), (10, (0, 20, 0), (0, 0, 0), 0), (10, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (12.6354, 10.5295, 13.0566), (-0.3334, 9.9794, 0.5472), (8.2753, 13.2212, 4.4691)),
)

#: Chains whose joints stand on both sides of the line from their start to their end, or off
#: any one plane, said and read off as :data:`BENDS`.
SIDES = (
    (((2, (0, 0, 70), (0, 0, 0), 0), (6, (0, 0, -60), (0, 0, 0), 0), (4, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (5.0542, 4.2118, 5.2226), (1.5394, -0.4881, 1.1798), (1.9809, 5.2486, 2.8816)),
    (((2, (0, 0, 70), (0, 0, 0), 0), (6, (0, 0, -60), (0, 0, 0), 0), (4, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (3.2491, 2.7076, 3.3574), (1.4966, -0.7738, 1.0777), (0.5543, 5.1236, 1.6543)),
    (((4, (0, 0, -20), (0, 0, 0), 0), (4, (0, 0, 50), (0, 0, 0), 0), (4, (0, 0, -40), (0, 0, 0), 0), (4, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (6.7389, 5.6157, 6.9635), (1.5008, 3.1304, 1.987), (1.9357, 6.9079, 3.2286), (4.2076, 3.8409, 4.4254)),
    (((3, (0, 0, -60), (0, 0, 0), 0), (4, (0, 0, 20), (0, 0, 0), 0), (3, (0, 0, 60), (0, 0, 0), 0), (3, (0, 0, -50), (0, 0, 0), 0), (3, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (4.3321, 3.6101, 4.4766), (2.1299, 0.7695, 1.9676), (0.0753, 4.064, 1.006), (0.8179, 6.6955, 2.2404), (2.011, 3.9679, 2.6099)),
    (((2, (12, -8, 70), (0, 0, 0), 0), (6, (-10, 15, -60), (0, 0, 0), 0), (4, (0, 0, 0), (0, 0, 0), 0)), (0, 0, 0), (3.2491, 2.7076, 3.3574), (0.0833, -0.7174, 1.8651), (0.7832, 5.2285, 1.4695)),
)

#: Lone joints a rotate plane handle turns, read off Maya 2025: where the chain ends in the
#: joint, its orient, the angles it prefers, the goal, the twist, and its axes in the world.
#: The pole is (1, 5, 2).
LONE = (
    ((10, 0, 0), (-22, 14, 16), (-48, -31, -69), (-7, -5, -2), -70, (-0.7926, -0.5661, -0.2265, 0.2085, 0.0973, -0.9732, 0.573, -0.8185, 0.0409)),
    ((0, -8, 0), (-27, 22, -73), (37, 44, 36), (3, 6, 9), 0, (0.0701, -0.8406, 0.5371, -0.2673, -0.5345, -0.8018, 0.9611, -0.0874, -0.2621)),
    ((0, 0, 9), (23, -58, 44), (-21, -75, -12), (7, 4, 6), 35, (0.6857, -0.6142, -0.3906, 0.2112, 0.6815, -0.7007, 0.6965, 0.398, 0.597)),
    ((9, 2, 4), (-51, -14, -56), (-64, 18, 78), (3, -6, -8), 35, (-0.0693, -0.8021, -0.5931, -0.1992, 0.5937, -0.7797, 0.9775, 0.0641, -0.2009)),
    ((2, -9, 4), (-20, -58, 47), (52, -27, 68), (-5, -7, 8), 0, (0.8017, -0.4141, 0.431, 0.5561, 0.7811, -0.284, -0.2191, 0.4674, 0.8565)),
    ((3, 3, -9), (45, -31, -43), (68, 36, 69), (5, 0, 8), 35, (-0.3933, 0.6954, 0.6014, 0.8019, 0.5795, -0.1456, -0.4498, 0.425, -0.7856)),
)


class TestStands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = MaText.parse(SCENE.encode("utf-8"))
        cls.values = MaEval(cls.text)
        cls.values.go(1.0)

    def holds(self, *names):
        for name in names:
            with self.subTest(node=name):
                (node,) = self.text.find(name)
                world = self.values.world(node)
                got = [world[i] for i in range(16) if i % 4 != 3]
                for value, want in zip(got, STANDS[name]):
                    self.assertAlmostEqual(value, want, delta=1e-3, msg=f"{got} is not {STANDS[name]}")

    def test_a_spline_chain_rolls_joint_by_joint(self):
        """Each joint swings onto its curve from no turn of its own, under the one above as the
        solver left that; the first takes the roll and each after it an even part of the
        twist besides. What angle a joint prefers says nothing.
        Fixed: 2026-12-21"""
        self.holds("rolled0", "rolled1", "rolled2", "rolled3")

    def test_a_spline_chain_in_a_mirrored_half_turns_as_its_twin(self):
        """Measured in Maya 2025: under a group mirrored along any axis each joint has the rotates
        its twin has under none, rolled and twisted alike. Bug, fixed 2026-12-23: a chain there
        folded back along its own curve."""
        for size in ((-1, 1, 1), (1, -1, 1), (1, 1, -1), (-1, -1, -1), (-1, -1, 1)):
            half = 'createNode transform -n "half";\n\tsetAttr ".s" -type "double3" {} {} {} ;\n'.format(*size)
            text = SCENE.replace('createNode joint -n "rolled0";', half + 'createNode joint -n "rolled0" -p "half";')
            text = MaText.parse(text.replace('createNode transform -n "rolled_curve";', 'createNode transform -n "rolled_curve" -p "half";').encode("utf-8"))
            values = MaEval(text)
            values.go(1.0)
            for name in ("rolled0", "rolled1", "rolled2", "rolled3"):
                with self.subTest(size=size, node=name):
                    world = values.world(text.find(name)[0])
                    got = [world[i] * size[i % 4] for i in range(16) if i % 4 != 3]
                    self.assertLess(max(abs(a - b) for a, b in zip(got, STANDS[name])), 1e-3, got)

    def test_a_chain_off_its_curve_strides_onto_it(self):
        """With Root on curve off the first joint stays where it is and each after it stands on
        the curve, its bone's length from the last; a curve out of reach is reached for.
        Fixed: 2026-12-21"""
        self.holds("loose0", "loose1", "loose2", "loose3")
        self.holds("far0", "far1", "far2", "far3")

    def test_a_part_of_a_solve_is_mixed_where_something_else_turns_the_joint(self):
        """A channel no key or wire sets holds what the solver left in it: of a solve taken in
        part it takes the whole. Fixed: 2026-12-21"""
        self.holds("part0", "part1", "part2")

    def test_a_handle_stands_where_maya_snaps_it(self):
        """A spline handle stands at its chain's end, turned as its effector, whatever sets it,
        and what hangs on it goes along. Fixed: 2026-12-21"""
        self.holds("rolled_handle", "rolled_rider", "loose_handle", "loose_rider", "far_handle", "far_rider")
        self.holds("off0", "off1", "off2", "part_handle", "part_rider", "kept_handle")


    def test_a_handle_that_lets_go_stands_by_its_own_numbers(self):
        """Whatever its solver, its Snap Enable and what sets it, as Maya plays (in serial and in
        parallel). Bug, fixed 2026-12-24: it stood at its chain's end, up to 4 cm off, as Maya's
        older evaluation leaves one there."""
        joints = [(3, (0, 0, 0), (0, 0, 40), 0), (3, (0, 0, 0), (0, 0, 0), 0)]
        for solver in ("ikRPsolver", "ikSCsolver"):
            for snap in ("yes", "no"):
                with self.subTest(solver=solver, snap=snap):
                    text = TestBends.scene(joints, (0, 0, 0), (1, 2, 0), ['setAttr "handle.ikb" 0;', f'setAttr "handle.hsh" {snap};'], solver)
                    self.assertLess(math.dist(MaEval(text).world(text.find("handle")[0])[12:15], (1, 2, 0)), 1e-6)


class TestFrames(unittest.TestCase):
    """A chain is solved in the frame its first joint turns in: 25 of one to three bones, half by the
    turn of their handle, under parents sized evenly and not, where Maya 2025 stands them."""

    def test_every_chain_bends_as_maya_bends_it(self):
        self.bends("ma_ik_frames", 75)

    def test_a_chain_that_sets_aside_the_size_it_hangs_in(self):
        """Bug, fixed 2026-12-28: under a joint sized unevenly whose size its first joint sets aside
        (*Segment Scale Compensate*, Maya's default) a chain stood up to 21 degrees off Maya's."""
        self.bends("ma_legs_sized", 245)

    def test_a_single_chain_whose_handle_is_sheared(self):
        """Bug, fixed 2026-12-28: a handle a person parents under an uneven node is sheared by Maya, to
        stand where it did, and its chain rolled up to 14 degrees off: a size of the handle's own, and
        so its shear, turns nothing."""
        self.bends("ma_single_sized", 180)

    def test_a_chain_with_a_group_between_its_joints(self):
        """Bug, fixed 2026-12-30: the solve turned the group too, as one more joint, where Maya turns
        joints alone: a knee under one that stands off the joint over it was up to 0.7 off."""
        self.bends("ma_grouped_leg", 270)

    def test_a_spline_chain_faces_up_by_the_axes_it_is_given(self):
        """Bug, fixed 2026-12-30: *Closest* always took the plus, so a chain stood turned about, and
        nothing said so."""
        self.bends("ma_spline_ups", 175)

    def test_a_spline_chain_whose_bones_run_another_way_than_forward(self):
        """Bug, fixed 2026-12-30: what a chain calls forward was laid along its curve, where Maya lays
        the bones; and its up was that of joints turned by their Rotate Axis too."""
        self.bends("ma_spline_odd", 95)

    def test_a_spline_chain_with_one_axis_forward_and_up_is_told(self):
        """Maya turns it a quarter one way or the other by what its rounding leaves (measured in Maya 2025)."""
        with gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_spline_odd.ma.gz"), "rb") as read:
            text = MaText.parse(read.read().replace(b'setAttr ".dwut" 3;', b'setAttr ".dwut" 3;\n\tsetAttr ".dwua" 6;', 1))
        self.assertEqual({"backwardIk": "a Forward and an Up along one axis"}, MaUnread(text, MaEval(text)).rolled())

    def bends(self, name, count):
        def held(ending):
            with gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", f"{name}.{ending}.gz"), "rb") as read:
                return read.read()

        text, truth = MaText.parse(held("ma")), json.loads(held("json"))
        truth.pop("moved", None)  # by a hand, which a landed scene is held to
        truth = {frame: {node: at for node, at in nodes.items() if not node.endswith(".points")} for frame, nodes in truth.items()}
        values, off = MaEval(text), {}
        for frame, nodes in truth.items():
            values.go(float(frame))
            for name, want in nodes.items():
                apart = max(abs(a - b) for a, b in zip(values.world(text.find(name)[0]), want))
                if apart > 1e-4:
                    off[name] = round(apart, 4)
        self.assertEqual(off, {})
        self.assertEqual(sum(map(len, truth.values())), count)


class TestShared(unittest.TestCase):
    """Arms two or three handles share, posed by hand, where Maya 2025 stands them (the X and Y of a joint's
    axes, its place): over one chain, from one joint, from two, in part, keyed, in every order in the file."""

    def test_a_joint_takes_the_handle_maya_solves_last(self):
        """Bug, fixed 2026-12-30: by *Priority* alone, one whose chain starts lower came before one of a
        higher priority, and an arm stood up to 40 cm off."""
        read = {}
        for ending in ("ma", "json"):
            with gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", f"ma_shared_handles.{ending}.gz"), "rb") as held:
                read[ending] = held.read()
        text, told, off = MaText.parse(read["ma"]), json.loads(read["json"]), {}
        for (frame, hand), stands in zip(told["poses"], told["stands"]):
            for name, at in hand.items():
                slider = name.endswith(".to")
                text.put(text.find(name[:-3] if slider else name)[0], *(("to", at) if slider else ("t", *at)), **({} if slider else {"kind": "double3"}))
            values = MaEval(text)
            values.go(float(frame))
            for joint, want in stands.items():
                world = values.world(text.find(joint)[0])
                apart = max(math.dist(world[12:15], want[6:]), *(10.0 * math.dist(world[at : at + 3], want[row : row + 3]) for at, row in ((0, 0), (4, 3))))
                if apart > 5e-3:
                    off[joint] = max(off.get(joint, 0.0), round(apart, 4))
        self.assertEqual(off, {})


class TestLoops(unittest.TestCase):
    """What an IK reads that stands on a joint it turns (``MaIk.loops``): Maya works out such
    a ring as one, and its parallel evaluation plays it from what the frame before left."""

    #: A turn off the last bone, put into the end joint's offset parent matrix.
    TURNS = ['createNode decomposeMatrix -n "seen";', 'createNode composeMatrix -n "turns";', 'connectAttr "j1.wm" "seen.imat";', 'connectAttr "seen.orz" "turns.irz";', 'connectAttr "turns.omat" "j2.opm";']

    def loops(self, *also):
        return MaIk.loops(TestBends.scene([(3, (0, 0, 0), (0, 0, 30), 0), (3, (0, 0, 0), (0, 0, 0), 0)], (0, 0, 0), (2, 1, 0), also))

    def test_what_the_solve_reads_of_itself_is_told(self):
        """Added: 2026-12-24"""
        for name, wire, path in (
            ("a network into the effector", 'connectAttr "j2.opm" "end.opm";', "handle: j1 < seen < turns < j2 < end"),
            ("a goal off the chain", 'connectAttr "seen.otx" "handle.tx";', "handle: j1 < seen < handle"),
            ("a bone's length off the chain", 'connectAttr "seen.otx" "j1.tx";', "handle: j1 < seen < j1"),
        ):
            with self.subTest(name):
                self.assertEqual(self.loops(*self.TURNS, wire), [path])

    def test_what_only_reads_the_chain_is_no_loop(self):
        """A foot turned off its shin, a goal off what stands beside the chain and what hangs
        the chain and its goal alike are no part of the solve. Added: 2026-12-24"""
        beside = ['createNode transform -n "goal";', 'createNode decomposeMatrix -n "there";', 'connectAttr "goal.wm" "there.imat";', 'connectAttr "there.otx" "handle.tx";']
        self.assertEqual(self.loops(), [])
        self.assertEqual(self.loops(*self.TURNS), [])
        self.assertEqual(self.loops(*beside), [])
        self.assertEqual(self.loops(*beside, 'connectAttr "j0.tx" "goal.tx";'), [])


class TestBends(unittest.TestCase):
    """How a chain bends to reach its goal."""

    @staticmethod
    def scene(joints, prefers, goal, also=(), solver="ikRPsolver", group=None):
        """*group*: ``(the joint one hangs from, its numbers)``, with what follows that joint in it."""
        said = ['//Maya ASCII 2025 scene', 'requires maya "2025";', "currentUnit -l centimeter -a degree -t film;", 'createNode joint -n "j0";']
        said.append('    setAttr ".pa" -type "double3" {} {} {};'.format(*prefers))
        held = {group[0]: "group"} if group else {}
        for at, (length, orient, prefer, order) in enumerate(joints):
            if at in held:
                said += [f'createNode transform -n "group" -p "j{at}";', *('    setAttr ".{}" -type "double3" {} {} {};'.format(plug, *value) for plug, value in group[1].items())]
            said.append(f'createNode joint -n "j{at + 1}" -p "{held.get(at, f"j{at}")}";')
            for plug, value in (("t", (length, 0, 0)), ("jo", orient), ("pa", prefer)):
                said.append('    setAttr ".{}" -type "double3" {} {} {};'.format(plug, *value))
            said.append(f'    setAttr ".ro" {order};')
        last = len(joints)
        said += [f'createNode ikEffector -n "end" -p "{held.get(last - 1, f"j{last - 1}")}";', 'createNode ikHandle -n "handle";']
        said += ['    setAttr ".t" -type "double3" {} {} {};'.format(*goal), '    setAttr ".pv" -type "double3" 1 5 2;', f'createNode {solver} -n "solver";']
        wires = [("j0.msg", "handle.hsj"), ("end.hp", "handle.hee"), ("solver.msg", "handle.hsv"), *((f"j{last}.t{x}", f"end.t{x}") for x in "xyz")]
        return MaText.parse("\n".join([*said, *(f'connectAttr "{a}" "{b}";' for a, b in wires), *also, ""]).encode("utf-8"))

    def test_a_chain_reaches_whatever_offset_matrix_a_part_of_it_stands_by(self):
        """Bug: the solve left out each joint's offset parent matrix, its effector's and its
        handle's, where a rig of Maya 2020 on often holds a rest or a control's place: a chain
        of 11 stood up to 19 off its goal, which Maya reaches. Fixed: 2026-12-24"""
        joints, off = [(3, (0, 0, 0), (0, 0, 30), 0), (3, (0, 10, 0), (0, 0, 20), 0)], "0.984807753 0.173648178 0 0 -0.173648178 0.984807753 0 0 0 0 1 0 0.4 0.3 -0.2 1"
        led = ['createNode transform -n "lead";', '    setAttr ".t" -type "double3" 1 2 0.5;', '    setAttr ".r" -type "double3" 10 20 0;', 'connectAttr "lead.wm" "{}.opm";']
        for part, held in [(part, [f'setAttr "{part}.opm" -type "matrix" {off};']) for part in ("j0", "j1", "j2", "handle")] + [(part, "\n".join(led).format(part).split("\n")) for part in ("j0", "handle")]:
            with self.subTest(part=part, led=len(held) > 1):
                more = ['connectAttr "j2.opm" "end.opm";'] if part == "j2" else []  # as Maya's own command does
                values = MaEval(self.scene(joints, (0, 0, 0), (4, 1, 0), [*held, *more]))
                values.go(1.0)
                at = [values.world(values.scene.find(name)[0])[12:15] for name in ("j2", "handle")]
                self.assertLess(math.dist(*at), 2e-3)

    def test_a_group_between_two_joints_is_turned_by_no_solve(self):
        """Where Maya 2025 stands them. Bug, fixed 2026-12-30: the group was taken for a joint, and turned;
        and past an uneven one each joint's angles were told again off axes that shear."""
        joints, off, turned = [(3, (0, 0, 0), (0, 0, 30), 0), (3, (0, 10, 0), (0, 0, 20), 0)], (0.5, 0.4, -0.3), (10, 20, 30)
        for at, group, knee in (
            (0, {"t": off}, (1.868238, 2.77705, 1.139159)),
            (0, {"t": off, "r": turned}, (1.975329, 2.941016, 1.064501)),
            (0, {"r": turned, "s": (1.2, 0.8, 1.1)}, (2.378036, 2.5714, 0.832375)),
            (1, {"t": off, "r": turned}, (0.857824, 2.726373, 0.911608)),
        ):
            with self.subTest(at=at, group=group):
                values = MaEval(self.scene(joints, (0, 0, 0), (4, 1, 0), group=(at, group)))
                values.go(1.0)
                stands = [values.world(values.scene.find(name)[0])[12:15] for name in ("j1", "j2")]
                self.assertLess(max(map(math.dist, stands, (knee, (4, 1, 0)))), 2e-4)
                chain, _tip = MaRigReading(MaTextScene(values.scene))._ik_chain(values.scene.find("handle")[0])
                self.assertEqual(["j0", "j1", "j2"], [joint.name for joint in chain])

    def test_a_chain_bends_along_a_line_in_its_joints_own_angles(self):
        """It folds the way its span shortens fastest from the angles its joints prefer, all of
        them together, and extends toward the straight chain. Each joint turned about the
        one hinge, by a like share, before: a knee whose axes stand off its bend was up to
        10 degrees out of its plane. Fixed: 2026-12-21"""
        self.bend(BENDS)

    def test_a_chain_bends_alike_from_a_rounding_off_the_angles_it_prefers(self):
        """Bug, fixed 2026-12-30: a slope was read over two millionths of a radian, and a turn of less than
        two hundredths of one is none (``MaMatrix.spun``): a knee that prefers 0.00006 degrees, what single
        precision leaves of 0, folded 0.35 degrees off Maya's."""
        stands = []
        for prefer in (0.0, 5.624942437902929e-05):
            text = self.scene([(4, (20, 0, 60), (0, 0, prefer), 0), (4, (0, 0, 0), (0, 0, 0), 0)], (0, 0, 0), (3, -1, 2))
            values = MaEval(text)
            values.go(1.0)
            stands.append(values.world(text.find("j1")[0]))
        self.assertLess(max(abs(a - b) for a, b in zip(*stands)), 1e-5)

    def test_of_two_handles_over_one_chain_the_one_of_the_higher_priority_leads_it(self):
        """Bug, fixed 2026-12-30: the one last in the file did, whatever its *Priority*, and where that took
        none of its solve the joints stood by their own channels, not by the other's (Maya 2025)."""
        joints, first, second = [(3, (0, 0, 0), (0, 0, 30), 0), (3, (0, 10, 0), (0, 0, 20), 0)], (4, 1, 0), (1, 4, 1)
        for name, priorities, blend, led in (("told later", (1, 2), 1, second), ("told sooner", (2, 1), 1, first), ("lets go", (1, 2), 0, first)):
            with self.subTest(name):
                grip = ['createNode ikEffector -n "end2" -p "j1";', 'createNode ikHandle -n "grip";', '    setAttr ".t" -type "double3" {} {} {};'.format(*second), '    setAttr ".pv" -type "double3" 1 5 2;']
                grip += [f'    setAttr ".hpr" {priorities[1]};', f'    setAttr ".ikb" {blend};', f'setAttr "handle.hpr" {priorities[0]};']
                grip += [f'connectAttr "{a}" "{b}";' for a, b in (("j0.msg", "grip.hsj"), ("end2.hp", "grip.hee"), ("solver.msg", "grip.hsv"), *((f"j2.t{x}", f"end2.t{x}") for x in "xyz"))]
                values = MaEval(self.scene(joints, (0, 0, 0), first, grip))
                values.go(1.0)
                self.assertLess(math.dist(values.world(values.scene.find("j2")[0])[12:15], led), 2e-3)

    def test_a_chain_bends_to_the_side_of_its_farthest_joint(self):
        """What the pole holds is the side of the joint farthest off the line from the chain's
        start to its end: one with joints on both sides (a dog's leg) bends as that one does,
        whatever its first bone does."""
        self.bend(SIDES)

    def test_two_joints_as_far_off_the_line_bend_a_chain_by_the_first_wherever_it_stands(self):
        """Bug, fixed 2026-12-25: a zigzag, whose joints stand as far off its line on either side,
        turned half over as its first joint moved by less than a file's rounding."""
        for place, more, side in (((0, 0, 80), 0, 1), ((0, 1e-13, 80), 0, 1), ((2.1e-13, 2.5e-13, 80), 0, 1), ((0, 0, 80), 1e-13, 1), ((0, 0, 80), 1e-12, -1), ((0, 0, 80), 1e-5, -1), ((0, 0, 80), -1e-5, 1)):
            with self.subTest(place=place, more=more):  # *more*: how much farther along its own Y the end stands
                also = ['setAttr "{}.t" -type "double3" {} {} {};'.format(joint, *at) for joint, at in (("j0", place), ("j1", (4, 1, 0)), ("j2", (4, -1, 0)), ("j3", (4, 1 + more, 0)))]
                goal = (3, -1, 74)
                text = self.scene([(4, (0, 0, 0), (0, 0, 0), 0)] * 3, (0, 0, 0), goal, also)
                values = MaEval(text)
                values.go(1.0)
                self.assertGreater(side * values.world(text.find("j0")[0])[10], 0.4)

    def test_a_lone_joint_holds_its_pole_by_the_axis_its_bone_runs_least_along(self):
        """Bug, fixed 2026-12-23: a joint alone under Maya's default solver took the shortest way
        to its goal and heeded no pole, up to 175 degrees off."""
        for tip, orient, prefers, goal, twist, axes in LONE:
            with self.subTest(tip=tip):
                also = ['setAttr "{}" -type "double3" {} {} {};'.format(plug, *value) for plug, value in (("j1.t", tip), ("j0.jo", orient))]
                text = self.scene([(0, (0, 0, 0), (0, 0, 0), 0)], prefers, goal, [*also, f'setAttr "handle.twi" {twist};'])
                values = MaEval(text)
                values.go(1.0)
                world = values.world(text.find("j0")[0])
                for value, want in zip([world[i] for i in range(12) if i % 4 != 3], axes):
                    self.assertAlmostEqual(value, want, delta=2e-4)

    def stands(self, rows):
        """*rows*, read off Maya 2025: ``(solver, the length of each bone along X, what the second joint
        prefers, the goal, the handle's rotate, the first joint's Y axis, each joint after it, and the second's
        orient, if any)``."""
        for solver, bones, prefers, goal, turned, up, places, *orient in rows:
            with self.subTest(solver=solver, bones=bones, prefers=prefers, goal=goal):
                joints = [(length, (0, 0, 0) if at or not orient else orient[0], (0, 0, 0) if at else prefers, 0) for at, length in enumerate(bones)]
                text = self.scene(joints, (0, 0, 0), goal, ['setAttr "handle.r" -type "double3" {} {} {};'.format(*turned)], solver)
                values = MaEval(text)
                values.go(1.0)
                got = [values.world(text.find("j0")[0])[4:7], *(values.world(text.find(f"j{at + 1}")[0])[12:15] for at in range(len(bones)))]
                for value, want in zip([v for row in got for v in row], [v for row in (up, *places) for v in row]):
                    self.assertAlmostEqual(value, want, delta=2e-4)

    def test_a_chain_turns_about_where_its_goal_is_right_behind_it(self):
        """Bug, fixed 2026-12-31: a chain stood pointing away from a goal opposite the way it runs."""
        none, back = (0, 0, 0), ((-3, 0, 0), (-6, 0, 0))
        self.stands(
            (
                ("ikSCsolver", (3, 3), none, (-6, 0, 0), none, (0, 1, 0), back),
                ("ikSCsolver", (3,), none, (-3, 0, 0), none, (0, 1, 0), back[:1]),
                ("ikRPsolver", (3, 3), none, (-6, 0, 0), none, (0, -0.3714, 0.9285), back),
                ("ikRPsolver", (3, 3), (0, 0, 30), (-6, 0, 0), none, (0, -0.9285, -0.3714), back),
                ("ikRPsolver", (3,), none, (-3, 0, 0), none, (0, -0.9285, -0.3714), back[:1]),
            )
        )

    def test_a_straight_chain_folds_only_where_a_rotate_plane_turns_two_bones(self):
        """Bug, fixed 2026-12-31: every straight chain folded toward its pole; Maya turns
        any other whole, and one whose second joint is oriented."""
        none, back = (0, 0, 0), ((-2, 0, 0), (-4, 0, 0), (-6, 0, 0))
        along = ((1.8974, 0.6325, 0), (3.7947, 1.2649, 0), (5.6921, 1.8974, 0))
        self.stands(
            (
                ("ikRPsolver", (3, 3), none, (4, 0, 0), none, (0, 0.3714, -0.9285), ((2, 2.0761, 0.8305), (4, 0, 0))),
                ("ikRPsolver", (3, 3), none, (1, 3, 2), none, (0.3586, -0.5976, 0.7171), ((0.8018, 2.4054, 1.6036), (1.6036, 4.8107, 3.2071)), (30, 0, 0)),
                ("ikSCsolver", (3, 3), none, (4, 1, 0), none, (-0.2425, 0.9701, 0), ((2.9104, 0.7276, 0), (5.8209, 1.4552, 0))),
                ("ikSCsolver", (3, 3), none, (1, 2, 1), (20, 30, 40), (-0.8994, 0.2834, 0.3327), ((1.2247, 2.4495, 1.2247), (2.4495, 4.899, 2.4495))),
                ("ikSCsolver", (2, 2, 2), none, (-3, 0, 0), none, (0, 1, 0), back),
                ("ikRPsolver", (2, 2, 2), none, (-6, 0, 0), none, (0, -0.9285, -0.3714), back),
                ("ikRPsolver", (2, 2, 2), none, (-3, 0, 0), none, (0, -0.9285, -0.3714), back),
                ("ikRPsolver", (2, 2, 2), none, (3, 1, 0), none, (0.2882, -0.8646, -0.4117), along),
            )
        )

    def test_a_long_chain_is_gone_over_once(self):
        """Bug, fixed 2026-12-28: what ties the nodes of a chain was worked out anew for each of its
        joints, each against all of them: a minute of the save of a chain of 200."""
        joints, reads = [types.SimpleNamespace(id=at) for at in range(1, 8)], []

        class Solve:
            handle, end, beneath = types.SimpleNamespace(id=8), types.SimpleNamespace(id=9), {}
            joints = property(lambda _self: reads.append(1) or joints)

        solve, values = Solve(), MaEval(MaText.parse(b""))
        with mock.patch.object(MaIk, "chains", lambda _values: {joint.id: solve for joint in joints}):
            self.assertEqual(set(values._solves()), set(range(1, 10)))
        self.assertEqual(len(reads), 1)
        self.assertEqual({uid: sorted(tied) for uid, tied in values._tied.items()}, {uid: list(range(1, 10)) for uid in range(1, 10)})

    def test_two_axes_a_hair_apart_hold_a_lone_joint_s_plane_by_the_last(self):
        """Maya's own solver takes the lesser down to a file's rounding: which it is comes and goes
        with that, so the last is said, with what the handle's twist is short of it."""
        for tip, ours, said, twist in (((4, 0, 0), 2, 2, 0), ((4, 0, 1e-16), 1, 2, 90), ((-4, 0, 1e-16), 1, 2, -90), ((0, 3, 1e-9), 0, 2, -90), ((1, 2, 3), 0, 0, 0), ((4, 0, 0.01), 1, 1, 0)):
            with self.subTest(tip=tip):
                self.assertEqual([MaIk.lone_hinge(tip, near).index(1.0) for near in (0.0, MaIk.LONE)], [ours, said])
                self.assertAlmostEqual(MaIk.lone_twist(tip), twist, 6)

    def test_a_lone_joint_s_twist_that_plays_is_past_its_handle_s_as_one_that_stands(self):
        """Bug, fixed 2026-12-24: one a key or a controller plays was said as the handle holds
        it, up to 90 degrees off."""
        keyed = 'createNode animCurveTA -n "by";\nsetAttr -s 2 ".ktv[0:1]"  1 10 10 40;\nconnectAttr "by.o" "handle.twi";'
        driven = 'createNode transform -n "ctl";\naddAttr -ci true -k true -sn "tw" -ln "tw" -at "double";\nsetAttr -k on ".tw" 10;\nconnectAttr "ctl.tw" "handle.twi";'
        for tip, past in (((4, 0, 0), 0.0), ((4, 0, 1e-16), 90.0)):
            for name, says in (("still", 'setAttr "handle.twi" 10;'), ("keyed", keyed), ("driven", driven)):
                with self.subTest(name, past=past):
                    text = self.scene([(0, (0, 0, 0), (0, 0, 0), 0)], (0, 0, 0), (2, 3, 0), ['setAttr "j1.t" -type "double3" {} {} {};'.format(*tip), says])
                    records = MaRigReading(MaTextScene(text)).graph()["records"]
                    (twist,) = [record["params"]["twist"] for record in records if record["op"] == "ik"]
                    if name == "still":
                        self.assertAlmostEqual(twist, 10.0 + past)
                        continue
                    if name == "keyed" and past:  # no number of the handle's own is it
                        self.assertEqual([round(key.value, 6) for key in KeyCurve.from_dict(twist["keys"]).keys], [10.0 + past, 40.0 + past])
                        continue
                    more = 0.0
                    for record in records:
                        if record["target"] == twist["plug"] and record["params"].get("offset"):
                            more, twist = more + record["params"]["offset"], record["sources"][0]
                    self.assertAlmostEqual(more, past)
                    self.assertIn(twist["plug"], ("/handle.twist", "/ctl.tw"))

    #: How far each joint turns at two reaches of the handle, in the chain :meth:`held` makes.
    TURNS = {"j1": ((12, 80), (28, 20)), "j2": ((12, 70), (28, 30))}

    def held(self):
        """A chain whose joints past the first are held at a turn told by how far its handle is:
        both ends of each limit driven, as a rigger locks a knee's angle to a leg's reach."""
        wires = [("j0.pm", "span.im1"), ("j0.t", "span.p1"), ("handle.pm", "span.im2"), ("handle.t", "span.p2"), ("move.o", "handle.tx")]
        also = ['createNode distanceBetween -n "span";', 'createNode animCurveTL -n "move";', '    setAttr ".tan" 2;', '    setAttr -s 2 ".ktv[0:1]"  1 28 11 12;']
        for joint, keys in self.TURNS.items():
            for axis in "XYZ":
                told = " ".join(f"{at} {turn if axis == 'Z' else 0}" for at, turn in keys)
                also += [f'createNode animCurveUA -n "{joint}_{axis}";', '    setAttr ".tan" 2;', f'    setAttr -s 2 ".ktv[0:1]"  {told};']
                also += [f'setAttr "{joint}.{end}Rot{axis}LimitEnable" yes;' for end in ("min", "max")]
                wires += [("span.d", f"{joint}_{axis}.i"), *((f"{joint}_{axis}.o", f"{joint}.{end}Rot{axis}Limit") for end in ("min", "max"))]
        return self.scene([(10, (0, 0, 0), (0, 0, 20), 0)] * 3, (0, 0, 20), (28, 0, 0), [*also, *(f'connectAttr "{a}" "{b}";' for a, b in wires)])

    def test_a_chain_held_by_its_reach_stands_so_whatever_is_asked_first(self):
        """2026-12-22: asked for a joint's place first, the solve read each limit while the
        distance waited on the solve, and kept the curve's first key for the rest of the frame."""
        text = self.held()
        for first in ("j3", "handle", "j1_Z"):
            values = MaEval(text)
            for frame in (1.0, 6.0, 11.0):
                values.go(frame)
                node = text.find(first)[0]
                values.get(node, "output") if first == "j1_Z" else values.world(node)
                share = (28 - values.number(text.find("handle")[0], "translateX")) / 16
                for joint, ((_near, most), (_far, least)) in self.TURNS.items():
                    with self.subTest(first=first, frame=frame, joint=joint):
                        self.assertAlmostEqual(math.degrees(values.number(text.find(joint)[0], "rotateZ")), least + (most - least) * share, places=4)

    def bend(self, rows):
        for joints, prefers, goal, *stands in rows:
            with self.subTest(joints=joints, goal=goal):
                text = self.scene(joints, prefers, goal)
                values = MaEval(text)
                values.go(1.0)
                for at, want in enumerate([*stands, goal]):
                    self.assertLess(math.dist(values.world(text.find(f"j{at + 1}")[0])[12:15], want), 2e-3)


if __name__ == "__main__":
    unittest.main()
