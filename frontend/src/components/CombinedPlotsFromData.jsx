import {useEffect, useState} from "react";
import { wrapText } from "../utils";

const PlotsFromData = ({dataForPlots, isUSAMap}) => {
    useEffect(() => {
        Plotly.newPlot('combined-plots-scatter',
            dataForPlots.map(plot => ({
                x: isUSAMap ? plot.data.locations.slice(0, -1) : plot.data.locationsFull.slice(0, -1),
                y: plot.data.z.slice(0, -1),
                type: 'scatter',
                mode: 'lines+markers',
                name: wrapText(plot.title, 30)
            }))
        );

        // Plotly.newPlot('combined-plots-scatter-log',
        //     dataForPlots.map(plot => ({
        //         x: isUSAMap ? plot.data.locations.slice(0, -1) : plot.data.locationsFull.slice(0, -1),
        //         y: plot.data.z.slice(0, -1),
        //         type: 'scatter',
        //         mode: 'lines+markers',
        //         name: wrapText(plot.title, 30)
        //     })),
        //     {
        //         yaxis: {
        //             type: 'log',
        //             autorange: true
        //         }
        //     }
        // );

        Plotly.newPlot('combined-plots-bar',
            dataForPlots.map(plot => ({
                x: isUSAMap ? plot.data.locations.slice(0, -1) : plot.data.locationsFull.slice(0, -1),
                y: plot.data.z.slice(0, -1),
                type: 'bar',
                name: wrapText(plot.title, 30)
            }))
        );

    }, [dataForPlots]);

    return (
        <div>
            <div id='combined-plots-scatter'></div>
            <div id='combined-plots-scatter-log'></div>
            <div id='combined-plots-bar'></div>

        </div>
    )
}

export default PlotsFromData;