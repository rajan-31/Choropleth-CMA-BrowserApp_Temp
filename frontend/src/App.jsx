import {useState, useEffect, useRef} from "react";
import { 
  BrowserRouter as Router,
  Routes,
  Route,
  Link
} from 'react-router-dom';
import axios from "axios";
import "./App.css"; 
import UsaChoroplethMaps from "./components/UsaChoroplethMaps";
import GlowingButton from './components/GlowingButton';
// import "primereact/resources/themes/lara-dark-teal/theme.css";
import "primereact/resources/themes/lara-light-teal/theme.css";
// import "primereact/resources/themes/lara-light-teal/fonts/InterVariable.woff2"
import "primeicons/primeicons.css"

import Papa from "papaparse";

import { PrimeReactProvider } from 'primereact/api';
import { FileUpload } from 'primereact/fileupload';
import { Button } from 'primereact/button';
import {Avatar} from "primereact/avatar";
import {Menu} from "primereact/menu";
import Loader from "./components/Loader.jsx";
import Loader_Text from "./components/Loader_Text.jsx";
import {Dialog} from "primereact/dialog";
import TypewriterMarkdown from "./components/TypewriterMarkdown.jsx";
import SampleImages from "./components/SampleImages.jsx";
import {Toast} from "primereact/toast";
import { Messages } from 'primereact/messages';
import {ProgressBar} from "primereact/progressbar";
import Footer from "./components/Footer.jsx";


function App() {
  // confiuration for prime react
  const primeReactConfig = {
    ripple: true,
    CSSTransition: true,
  }

  const [files, setFiles] = useState([]);
  const [progress, setProgress] = useState([]);
  const [results, setResults] = useState(null);
  const [aiGenerateSummary, setAIGeneratedSummary] = useState(null)
  const [error, setError] = useState(null);
  const [sessionID, setSessionID] = useState(null);

  const [aiSummaryVisible, setAISummaryVisible] = useState(false);
  const [aiSummaryAnimate, setAISummaryAnimate] = useState(true)

  const [showSampleImages, setShowSampleImages] = useState(false);
  const [selectedSampleImages, setSelectedSampleImages] = useState([]);

  const toast = useRef(null);
  const msg = useRef(null);
  const fileuploadRef = useRef(null);

  // Handle file selection (allow multiple files)
  const handleFileChange = (e) => {
    const selected = Array.from(e.files || []);

    if (selected.length > 10) {
      toast.current.show({ severity: 'error', summary: 'Error', detail: 'Please select maximum of 10 files!', life: 3000 });
      if (fileuploadRef.current) fileuploadRef.current.clear();
      setFiles([]);
      return;
    }

    const allowedTypes = ['image/png', 'image/jpeg']; 
    const validFiles = selected.filter((f) => allowedTypes.includes(f.type));
    const invalidFiles = selected.filter((f) => !allowedTypes.includes(f.type));

    if (invalidFiles.length > 0) {
      const names = invalidFiles.map((f) => f.name).join(', ');
      toast.current.show({
        severity: 'warn',
        summary: 'Some files were removed',
        detail: `Removed invalid file type(s): ${names}. Only PNG, JPG or JPEG are allowed.`,
        life: 4000
      });

      if (validFiles.length === 0) {
        if (fileuploadRef.current) fileuploadRef.current.clear();
        setFiles([]);
        return;
      }

      setFiles(validFiles);
      if (fileuploadRef.current && fileuploadRef.current.setFiles) {
        fileuploadRef.current.setFiles(validFiles);
      }
      return;
    }

    setFiles(selected);
  };

  
  const handleUpload = async () => {
    if (!files || files.length === 0) {
      alert("Please select one or more files.");
      return;
    }
    if (files.length > 10) {
      alert("Please select a maximum of 10 files.");
      return;
    }


    const formData = new FormData();
    files.forEach((file) => {
      formData.append("files", file);
    });

    try {
      setError(null);
      setProgress([]);
      setResults(null);
      setAIGeneratedSummary(null)
      setSessionID(null);
      setUploadProgress(0);

     const uploadResponse = await axios.post(`${import.meta.env.VITE_BACKEND_URL}/predict`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
         withCredentials: true,
         onUploadProgress: (progressEvent) => {
          const percent = Math.round((progressEvent.loaded * 100) / progressEvent.total);
          setUploadProgress(percent);
        }
      });

        // msg.current.clear();
        // msg.current.show({ id: '2', sticky: true, severity: 'info', summary: 'Info', detail: "Results will be sent to your email, even if you leave now.", closable: true });

      const newSessionId = uploadResponse.data.session_id; // Unique session ID
      console.log("Session ID:", newSessionId," type:",typeof(newSessionId));
      setSessionID(newSessionId);
      const source = new EventSource(`${import.meta.env.VITE_BACKEND_URL}/predict-stream?session_id=${newSessionId}`,{withCredentials:true});

      source.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          console.log("Received SSE data:", data);
          if (data.progress) {
            setProgress(data.progress);
          }
          
          if (data.Results) {
            setResults(data.Results);
            setAIGeneratedSummary(data.Summary);
            source.close();
          }
          if(data.status==="success") {
            // msg.current.clear();
            // msg.current.show({ id: '3', sticky: true, severity: 'success', summary: 'Info', detail: "Results are sent to your email.", closable: true });
            
            // Add session_id to the current URL without reloading the page
            try {
              const url = new URL(window.location.href);
              console.log(url);
              url.searchParams.set('session_id', newSessionId);
              window.history.replaceState(null, '', url.toString());
            } catch (err) {
              console.warn('Could not update URL with session_id', err);
            }
            
          }
          if(data.status==="fail"){
            setResults(null);
            setError("Image uploaded is not a valid choropleth map image. Please upload a valid image.");
            showMsg("Image uploaded is not a valid choropleth map image. Please upload a valid image.");
            setAIGeneratedSummary(data.Summary);
            source.close();
          }
        } catch (err) {
          console.error("Error parsing SSE data", err);
        }
      };
      
      source.onerror = () => {
        source.close();
        setError("Error receiving updates.");
      };
    } catch (err) {
      console.error(err);
      setError("Error uploading file(s)");
      setUploadProgress(0);
    }
    const progress_updates = [
      {"step": 1, "label": "Uploading Images to Server", "status": "completed"},
      {"step": 2, "label": "Classification of Map Legend Type", "status": "processing"},
      {"step": 3, "label": "Segmentation of Map Components", "status": "processing"},
      {"step": 4, "label": "Segmentation of State Boundaries", "status": "processing"},
      {"step": 5, "label": "Text Data Extraction using OCR", "status": "processing"},
      {"step": 6, "label": "State Color to Legend Data Mapping", "status": "processing"}
    ];
    setProgress(progress_updates);
  };

  
  const handleDownload = async () => {
    try {
      const response = await axios.get(`${import.meta.env.VITE_BACKEND_URL}/static/results/${sessionID}/data.csv`, {
        responseType: "blob", // Important for handling binary data
          withCredentials: true,
      });
      
      const url = window.URL.createObjectURL(new Blob([response.data]));
      const link = document.createElement("a");
      link.href = url;
      link.setAttribute("download", "results.csv");
      document.body.appendChild(link);
      link.click();
      link.remove();
    } catch (err) {
      console.error("Error downloading file", err);
      setError("Error downloading file");
    }
  };

  
  const renderStepper = () => {
  
    return (
      <div className="stepper-container">
        
        <div className="stepper-line" />
        {/* Render each step */}
        {progress.map((stepObj, index) => {
          const isCompleted = stepObj.status === "completed";
          const isProcessing = stepObj.status === "processing";
          const isPending = stepObj.status === "pending";

          let circleClass = "step-circle";
          if (isCompleted) circleClass += " step-completed";
          if (isProcessing) circleClass += " step-processing";
          if (isPending) circleClass += " step-pending";


          return (
            <div className="step-item" key={index}>
              <div className={circleClass}>
                {isCompleted && <span className="check-mark">&#10003;</span>}
                {isProcessing && <span className="processing-animation" />}
              </div>
              <div className="step-label">{stepObj.label}</div>
            </div>
          );
        })}
      </div>
    );
  };

  
  const renderTable = () => {
    if (!results || !Array.isArray(results) || results.length === 0) return null;
    const headers = Object.keys(results[0]); 

    return (
        <div style={{overflow: 'auto', maxHeight: 500, marginBlock: 20}}>
          <table className="results-table">
            <thead>
            <tr>
              {headers.map((header, idx) => (
                  <th key={idx}>{header}</th>
              ))}
            </tr>
            </thead>
            <tbody>
            {results.map((row, rowIndex) => (
                <tr key={rowIndex} className={rowIndex % 2 ? "row-odd" : "row-even"}>
                  {headers.map((header, cellIndex) => (
                      <td key={cellIndex}>{row[header]}</td>
                  ))}
                </tr>
            ))}
            </tbody>
          </table>
        </div>

    );
  };

  const handleVisualizeClick = () => {
    window.scrollTo(0, 0); // Scroll to top-left
  };

  const copySharableLink = () => {
    const copyLink = `${import.meta.env.VITE_FRONTEND_URL}/?session_id=${sessionID}`;
    navigator.clipboard.writeText(copyLink)
        .then(() => {
            toast.current.show({ severity: 'success', summary: 'Success', detail: 'Successfully copied link!', life: 3000 });
        })
        .catch(() => {
            toast.current.show({ severity: 'error', summary: 'Error', detail: 'Failed to copy link!', life: 3000 });
        });
  };

  const handleLoadSampleImages = async () => {
    if (selectedSampleImages.length === 0) {
      toast.current.show({ severity: 'warn', summary: 'Warning', detail: 'Please select at least one image!', life: 3000 });
      return;
    }

    const totalFiles = files.length + selectedSampleImages.length;
    if (totalFiles > 10) {
      toast.current.show({ severity: 'error', summary: 'Error', detail: `Cannot load ${selectedSampleImages.length} files. Maximum 10 files allowed (currently ${files.length})!`, life: 3000 });
      return;
    }

    try {
      const loadedFiles = [];
      for (const imagePath of selectedSampleImages) {
        const response = await axios.get(
          `${import.meta.env.VITE_BACKEND_URL}/static/sample_images/${imagePath}`,
          { responseType: 'blob', withCredentials: true }
        );
        const file = new File([response.data], imagePath, { type: response.data.type });
        
        file.objectURL = URL.createObjectURL(response.data);
        
        loadedFiles.push(file);
      }
      
      // Merge with existing files
      const allFiles = [...files, ...loadedFiles];
      setFiles(allFiles);
      
      // Update FileUpload component with all files
      if (fileuploadRef.current) {
        fileuploadRef.current.setFiles(allFiles);
      }
      
      setShowSampleImages(false);
      setSelectedSampleImages([]);
      toast.current.show({ severity: 'success', summary: 'Success', detail: `${loadedFiles.length} image(s) loaded successfully!`, life: 3000 });
    } catch (error) {
      console.error('Error loading sample images:', error);
      toast.current.show({ severity: 'error', summary: 'Error', detail: 'Failed to load sample images!', life: 3000 });
    }
  };

  // ============================================
    const [user, setUser] = useState(null);

    useEffect(() => {
        const fetchUser = async () => {
            try {
                const response = await axios.get(`${import.meta.env.VITE_BACKEND_URL}/auth/status`, {withCredentials: true});
                setUser(response.data.user);
            } catch (error) {
                setUser(null);
                console.log(error)
            }
        };
        fetchUser();


        // If user opened the page from email
        const params = new URLSearchParams(window.location.search);
        const hasSessionId = params.has('session_id');

        const setupEmailedResults = async () => {
            const sessionId = params.get('session_id');
          setSessionID(sessionId)
            setAISummaryAnimate(false);

          try {
              const resCsv = await axios.get(`${import.meta.env.VITE_BACKEND_URL}/static/results/${sessionId}/data.csv`, { responseType: 'text' });
              // await new Promise(resolve => setTimeout(resolve, 10 * 1000));

              const result = Papa.parse(resCsv.data, { header: true }).data;
              result.pop(); // remove empty item
              // console.log(result); // JSON array


              const resAIGeneratedSummary = await axios.get(`${import.meta.env.VITE_BACKEND_URL}/static/results/${sessionId}/ai_generated_summary.txt`, { responseType: 'text' });
              setAIGeneratedSummary(resAIGeneratedSummary.data)

              const fileNames = Object.values(result[result.length-1]);
              const loadedFiles = [];

              for(let i=1; i<=fileNames.length-1; i++) {
                const res = await axios.get(`${import.meta.env.VITE_BACKEND_URL}/static/results/${sessionId}/${fileNames[i]}`, { responseType: 'blob' });
                const file = new File([res.data], fileNames[i], { type: res.data.type });
                loadedFiles.push(file);
              }

              setFiles(loadedFiles);
              setResults(result);

              setProgress([
                { step: 1, label: "Uploading Images to Server", status: "completed" },
                { step: 2, label: "Classification of Map Legend Type", status: "completed" },
                { step: 3, label: "Segmentation of Map Components", status: "completed" },
                { step: 4, label: "Segmentation of State Boundaries", status: "completed" },
                { step: 5, label: "Text Data Extraction using OCR", status: "completed" },
                { step: 6, label: "State Color to Legend Data Mapping", status: "completed" }
              ]);
            } catch (err) {
              console.log(err);
              setSessionID(null)
              setError("Your data may have been deleted from our servers due to being uploaded a long time ago, or something went wrong!")
            }
        }

        if (hasSessionId) {
          setupEmailedResults()
        }
    }, []);

    const handleLogin = () => {
        window.location.href = `${import.meta.env.VITE_BACKEND_URL}/login`;
    };

    const handleLogout = async () => {
        setUser(null)
        try {
            await axios.get(`${import.meta.env.VITE_BACKEND_URL}/logout`, {withCredentials: true});
        } catch (error) {
            console.log(error)
        }
    }
    
    const showMsg = (error) => {
        msg.current.clear();
        msg.current.show({ id: '1', sticky: true, severity: 'error', summary: 'Error', detail: error, closable: false });
    }

  // ============================================

    const dropDownRef = useRef(null)

    const [uploadProgress, setUploadProgress] = useState(0);

  return (
      <PrimeReactProvider value={primeReactConfig}>
          <Toast ref={toast} />
          
    <Router>
      <div className="app-container">
          <div style={{marginBottom: 10, display: "flex", justifyContent: "end", alignItems: "center", gap: 10}}>
              {user ? (<>
                  <div><span style={{color: "var(--primary-color)"}}>Hello</span>, <span style={{fontSize: "1.5rem"}}>{user.name}</span></div>
                  <div style={{flexGrow: 1}}></div>

                {progress.length<=0 && !sessionID && 
                  <Button label="Sample Images" icon="pi pi-images" size="small" outlined rounded onClick={() => setShowSampleImages(true)} />
                }

                <Avatar image={user.picture} size="large" shape="circle"
                        imageFallback={`/images/fallback_profile_image.png`}
                />

                  <Menu popup ref={dropDownRef} style={{marginTop: "10px"}}
                    model={[{
                        label: "Logout",
                        icon: "pi pi-sign-out",
                        command: () => {handleLogout()},
                    }]}
                  />
                  <Button icon="pi pi-angle-down" text
                    onClick={(event) => dropDownRef.current.toggle(event)}
                  />
              </>): (
                  <></>
              )}
          </div>
        <Routes>
          <Route
            path="/"
            element={
              <>
                <div style={{ 
    textAlign: 'center', 
    fontFamily: "'Poppins', sans-serif", 
    padding: '30px',
    background: 'url("/images/wall7.png") center/cover no-repeat, #1a1a1a',
    backdropFilter:'20px',
    color: 'white',
    borderRadius:'35px',
    boxShadow: '0 10px 40px rgba(0,0,0,0.1)'
}}>

    <div style={{ 
        fontSize: '36px', 
        fontWeight: 'bold', 
        color: '#fff', 
        textShadow: '2px 2px 4px rgba(0,0,0,0.2)',
        paddingBottom: '10px'
    }}>
        <h2>Choropleth Map Analytics</h2>
    </div>
    <div style={{ 
        fontSize: '18px', 
        marginTop: '10px', 
        maxWidth: '600px', 
        marginLeft: 'auto', 
        marginRight: 'auto', 
        lineHeight: '1.5',
        padding: '15px',
        background: 'rgba(255, 255, 255, 0.2)', 
        boxShadow: '0px 4px 15px rgba(0, 0, 0, 0.5)',
        backdropFilter: 'blur(10px)',
        borderRadius: '10px',
        color:'#fff'
    }}>
        An End-to-End System for Reverse Engineering Choropleth Map Images
    </div>
</div>
              {user ? (<>
                  {progress.length<=0 && sessionID &&(
                      <div className="loader-container">
                          <Loader />
                          <Loader_Text />
                      </div>
                  )}

                {/* File Upload Form */}
                {progress.length<=0 && !sessionID && (<div className="form-container">
                  <FileUpload
                      disabled={uploadProgress>0}
                      ref={fileuploadRef}
                      multiple
                      accept="image/png,image/jpeg,image/jpg"
                      maxFileSize={500000} // 500 KB
                      files={files}
                      onSelect={handleFileChange}
                      onClear={() => setFiles([])}
                      onRemove={(e) => setFiles(files.filter((f) => f !== e.file))}
                      customUpload={true}
                      uploadHandler={handleUpload}
                      progressBarTemplate={<ProgressBar
                          value={uploadProgress} style={{width: "100%", height: 20}}
                          pt={{
                              root: {
                                  style: {borderRadius: 0}
                              }
                          }}
                      ></ProgressBar>}
                  />
                </div>)}

                



                {progress && progress.length > 0 && !error && renderStepper()}

                  <Messages ref={msg}
                    style={{marginTop: 30}}
                    pt={{
                        root: {
                            style: {
                                width: "fit-content",
                                marginInline: "auto"
                            }
                        }
                    }}
                  />

                {results && (
                  <div className="results-section">
                    <h3 className="subtitle">Results
                        <Button label="Share" icon="pi pi-share-alt" rounded text aria-label="Share" iconPos="right" onClick={copySharableLink}
                                tooltip="Copy link to results"
                        />
                    </h3>
                    {renderTable()}
                  
                    <div className="action-buttons">
                      <Button label="New Analysis" onClick={() => window.location.href = "/"} icon="pi pi-refresh" severity="help" rounded raised/>
                      <Link to={sessionID ? `/visualize?session_id=${sessionID}` : '/'}>
                        <Button label="View Visualizations" onClick={handleVisualizeClick} icon="pi pi-chart-bar" severity="info" rounded raised/>
                      </Link>

                        <Button label="Download Results" onClick={handleDownload} icon="pi pi-download" severity='success' rounded raised/>
                        <GlowingButton label="AI" onClick={() => setAISummaryVisible(true)} />
                    </div>
                  </div>
                )}

                {/* Error Handling */}
                {error && <div style={{marginBlock: "20px"}}>
                      <Button label="Try Again" icon="pi pi-refresh" onClick={() => window.location.href = "/"} severity="danger" rounded raised/>
                  </div>}
              </>) : (
                <div style={{marginBlock: "20px"}}>
                    <Button label="Sign in with Google" icon="pi pi-google" onClick={handleLogin}></Button>
                </div>
                )}

                <Dialog header="AI Generated Summary" visible={aiSummaryVisible} style={{ width: '90vw', maxWidth: 1000, height: '90%' }}
                        onHide={() => {
                            if (!aiSummaryVisible) return;
                            setAISummaryVisible(false);
                            setAISummaryAnimate(false)
                        }}
                        blockScroll={true}
                >
                    <TypewriterMarkdown text={aiGenerateSummary} speed={80} animate={aiSummaryAnimate} />
                </Dialog>

                <Dialog header="Select Sample Images to Use" visible={showSampleImages} style={{ width: '90vw', maxWidth: 1000, height: '90%' }}
                        onHide={() => {
                            setShowSampleImages(false);
                            setSelectedSampleImages([]);
                        }}
                        blockScroll={true}
                        footer={(<div style={{marginBottom: "-10px", marginTop: "10px"}}>
                            <Button label="Use" icon="pi pi-check" onClick={handleLoadSampleImages} size="small"/>
                            <Button label="Close" icon="pi pi-times" onClick={() => {
                                setShowSampleImages(false);
                                setSelectedSampleImages([]);
                            }} text size="small"/>
                        </div>)}
                >
                    <SampleImages selectedImages={selectedSampleImages} setSelectedImages={setSelectedSampleImages} />
                </Dialog>
              </>
            }
          />
          <Route path="/visualize" element={<UsaChoroplethMaps parsedData={JSON.parse(JSON.stringify(results))} files={files} toast={toast} user={user} />} />
        </Routes>
      </div>
        <Footer />
    </Router>
      </PrimeReactProvider>
  );
}

export default App;
