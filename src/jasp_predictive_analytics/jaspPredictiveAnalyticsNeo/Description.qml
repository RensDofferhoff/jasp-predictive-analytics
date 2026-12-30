import QtQuick
import JASP.Module

Description
{
	name:			"jaspPredictiveAnalyticsNeo"
	title: 			qsTr("Predictive Analytics (NEO)")
	description: 	qsTr("This module offers time series predictions and combines them with quality control concepts. That way one can predict whether a process will exceed a specified boundary in the future.")
	version:		"0.1.0"
	author:			"JASP Team"
	maintainer:		"JASP Team"
	website:		"https://jasp-stats.org"
	license:		"GPL (>= 2)"
	icon: 			"icon.png"
	hasWrappers:	false
	preloadData:  	false

	Analysis
	{
		title: "Predictive Analytics"
		func: "predictiveAnalytics"
		qml: "predictiveAnalytics.qml"
	}
}
