import "./Footer.css";

const Footer = () => {
    const currentYear = new Date().getFullYear();
    
    return (
        <footer>
            <div className="footer-content">
                <div className="footer-attribution">
                    <p>
                        Created at <a href="https://www.iiitb.ac.in/GVCL/" target="_blank" rel="noopener noreferrer" className="footer-link">GVCL</a> (Graphics-Visualization-Computing Lab)
                    </p>
                    <p>
                        <a href="https://iiitb.ac.in/" target="_blank" rel="noopener noreferrer" className="footer-link">IIIT Bangalore</a>
                    </p>
                </div>
                <div className="footer-copyright">
                    <p>&copy; {currentYear} IIIT Bangalore. All rights reserved.</p>
                </div>
            </div>
        </footer>
    );
}

export default Footer;