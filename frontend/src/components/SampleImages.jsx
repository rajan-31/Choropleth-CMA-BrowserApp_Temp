import axios from "axios";
import { useState, useEffect } from "react";

import { Checkbox } from "primereact/checkbox";

import "./SampleImages.css";

const SampleImages = ({ selectedImages, setSelectedImages }) => {
    const [sampleImagesInfo, setSampleImagesInfo] = useState(null);     // { "src": "local", "paths": ["precip_2017.png"] }

    useEffect(() => {
        const fetchSampleImagesInfo = async () => {
            try {
                const response = await axios.get(`${import.meta.env.VITE_BACKEND_URL}/static/sample_images/info.json`, {
                    withCredentials: true,
                });
                setSampleImagesInfo(response.data);
            } catch (error) {
                console.error("Error fetching sample images info:", error);
            }
        };

        fetchSampleImagesInfo();
    }, []);

    return (
        <div className="sample-images">
            <div className="image-list">
                {sampleImagesInfo && sampleImagesInfo.paths.map((image, index) => (
                    <div className="image-item" key={index}>
                        <Checkbox className="image-checkbox" checked={selectedImages.includes(image)} onChange={(e) => {
                            if (e.checked) {
                                setSelectedImages([...selectedImages, image]);
                            } else {
                                setSelectedImages(selectedImages.filter(img => img !== image));
                            }
                        }} />
                        <img
                            src={`${sampleImagesInfo.src === "local" ? `${import.meta.env.VITE_BACKEND_URL}/static/sample_images/` : ""}${image}`} 
                            alt={`Sample ${index}`}
                        />
                    </div>
                ))}
            </div>
        </div>
    );
}

export default SampleImages;