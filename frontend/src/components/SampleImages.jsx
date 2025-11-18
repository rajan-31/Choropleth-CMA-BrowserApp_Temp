import axios from "axios";
import { useState, useEffect } from "react";

import { Checkbox } from "primereact/checkbox";

import "./SampleImages.css";

const SampleImages = ({ selectedImages, setSelectedImages }) => {
    const [sampleImagesInfo, setSampleImagesInfo] = useState(null);     // { "src": "local", "paths": ["precip_2017.png"] }
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState(null);

    useEffect(() => {
        const fetchSampleImagesInfo = async () => {
            try {
                setLoading(true);
                const response = await axios.get(`${import.meta.env.VITE_BACKEND_URL}/static/sample_images/info.json`, {
                    withCredentials: true,
                });
                setSampleImagesInfo(response.data);
                setError(null);
            } catch (error) {
                console.error("Error fetching sample images info:", error);
                setError("Failed to load sample images");
            } finally {
                setLoading(false);
            }
        };

        fetchSampleImagesInfo();
    }, []);

    if (loading) return <div>Loading sample images...</div>;
    if (error) return <div>Error: {error}</div>;
    if (!sampleImagesInfo) return <div>No sample images available</div>;

    return (
        <div className="sample-images">
            <div className="image-list">
                {sampleImagesInfo.paths.map((image, index) => (
                    <div className="image-item" key={index}>
                        <Checkbox className="image-checkbox" checked={selectedImages.includes(image)} 
                            onChange={(e) => {
                                if (e.checked) {
                                    setSelectedImages([...selectedImages, image]);
                                } else {
                                    setSelectedImages(selectedImages.filter(img => img !== image));
                                }
                            }} 
                        />
                        <img
                            src={`${sampleImagesInfo.src === "local" ? `${import.meta.env.VITE_BACKEND_URL}/static/sample_images/` : ""}${image}`} 
                            alt={`Sample ${index}`}
                            onClick={() => {
                                if (selectedImages.includes(image)) {
                                    setSelectedImages(selectedImages.filter(img => img !== image));
                                } else {
                                    setSelectedImages([...selectedImages, image]);
                                }
                            }}
                            style={{ cursor: 'pointer' }}
                        />
                    </div>
                ))}
            </div>
        </div>
    );
}

export default SampleImages;