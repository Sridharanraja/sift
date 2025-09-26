# app.py
import streamlit as st
import os
import io
import pickle
import time
from PIL import Image
import numpy as np
import cv2
from skimage.feature import local_binary_pattern

st.set_page_config(
    page_title="Cow Identification System", 
    page_icon="🐄", 
    layout="wide"
)

# ----------------- Settings / Paths -----------------
DATA_DIR = "cow_db_streamlit"
DB_FILE = os.path.join(DATA_DIR, "cow_db.pkl")
IMG_DIR = os.path.join(DATA_DIR, "images")

# Ensure directories exist
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs("data", exist_ok=True)

# Use consistent database path
DB_PATH = DB_FILE

# ----------------- Parameters -----------------
SIFT_FEATURES = 2000
CLAHE_CLIP = 2.0
RATIO_TEST = 0.75
TOP_K = 5
LBP_P, LBP_R = 8, 1
TARGET_SCORE_ACCEPT = 0.45

# ----------------- Initialize Computer Vision Components -----------------
@st.cache_resource
def initialize_cv_components():
    """Initialize SIFT/ORB and CNN components with caching"""
    components = {
        'sift': None,
        'use_sift': False,
        'cnn_embedder': None,
        'use_cnn': False
    }
    
    # Initialize SIFT or fallback to ORB
    try:
        components['sift'] = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
        components['use_sift'] = True
    except Exception:
        components['sift'] = cv2.ORB_create(nfeatures=2000)
        components['use_sift'] = False
    
    # Try to initialize CNN embeddings
    try:
        import torch
        import torchvision.transforms as T
        import torchvision.models as models
        
        dev = torch.device("cpu")
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        resnet.fc = torch.nn.Identity()
        resnet.eval().to(dev)
        
        transform = T.Compose([
            T.Resize((224, 224)), 
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        def cnn_embed(img_bgr):
            img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(img)
            t = transform(pil).unsqueeze(0).to(dev)
            with torch.no_grad():
                out = resnet(t).cpu().numpy().reshape(-1)
                out = out / (np.linalg.norm(out) + 1e-9)
            return out.astype(np.float32)
        
        components['cnn_embedder'] = cnn_embed
        components['use_cnn'] = True
        
    except Exception:
        components['cnn_embedder'] = None
        components['use_cnn'] = False
    
    return components

# Initialize components
cv_components = initialize_cv_components()
sift = cv_components['sift']
USE_SIFT = cv_components['use_sift']
cnn_embedder = cv_components['cnn_embedder']
USE_CNN = cv_components['use_cnn']

# ----------------- KeyPoint Serialization Functions -----------------
def serialize_keypoints(keypoints):
    """Convert OpenCV KeyPoints to serializable format"""
    if not keypoints:
        return []
    return [(kp.pt, kp.size, kp.angle, kp.response, kp.octave, kp.class_id) for kp in keypoints]

def deserialize_keypoints(data):
    """Convert serialized data back to OpenCV KeyPoints"""
    if not data:
        return []
    return [cv2.KeyPoint(pt[0], pt[1], size, angle, response, octave, class_id)
            for pt, size, angle, response, octave, class_id in data]

def serialize_features(kp, des, lbp, emb):
    """Serialize all features for storage"""
    # Determine descriptor type based on current global setting
    desc_type = "sift" if USE_SIFT else "orb"
    
    return {
        'kp': serialize_keypoints(kp),
        'des': des.tolist() if des is not None else None,
        'des_type': desc_type,  # Store descriptor type for proper deserialization
        'lbp': lbp.tolist() if lbp is not None else None,
        'emb': emb.tolist() if emb is not None else None
    }

def deserialize_features(features):
    """Deserialize features from storage with proper descriptor type handling"""
    kp = deserialize_keypoints(features.get('kp', []))
    
    # Handle descriptor type - default to SIFT for legacy records
    des_type = features.get('des_type', 'sift')
    des = None
    if features.get('des') is not None:
        if des_type == 'orb':
            # ORB descriptors are uint8
            des = np.array(features['des'], dtype=np.uint8)
        else:
            # SIFT descriptors are float32
            des = np.array(features['des'], dtype=np.float32)
    
    lbp = np.array(features['lbp'], dtype=np.float32) if features.get('lbp') is not None else None
    emb = np.array(features['emb'], dtype=np.float32) if features.get('emb') is not None else None
    return kp, des, lbp, emb

# ----------------- Database Functions -----------------
def load_db():
    """Load the cow database safely"""
    if os.path.exists(DB_PATH):
        try:
            with open(DB_PATH, "rb") as f:
                db = pickle.load(f)
                # Ensure all entries are properly structured
                return db if isinstance(db, dict) else {}
        except Exception as e:
            st.error(f"Error loading database: {e}")
            return {}
    return {}

def save_db(db):
    """Save the cow database safely"""
    try:
        # Create a backup before saving
        backup_path = DB_PATH + ".backup"
        if os.path.exists(DB_PATH):
            import shutil
            shutil.copy2(DB_PATH, backup_path)
        
        with open(DB_PATH, 'wb') as f:
            pickle.dump(db, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        # Remove backup if save was successful
        if os.path.exists(backup_path):
            os.remove(backup_path)
            
        return True
    except Exception as e:
        st.error(f"Error saving database: {e}")
        # Restore from backup if available
        backup_path = DB_PATH + ".backup"
        if os.path.exists(backup_path):
            import shutil
            shutil.copy2(backup_path, DB_PATH)
        return False

# ----------------- Image Processing Functions -----------------
def preprocess(img_bgr):
    """Preprocess image for feature extraction"""
    if img_bgr is None:
        return None
        
    img = img_bgr.astype(np.uint8)
    if img.ndim == 3:
        # Simple gray-world color constancy
        m = img.reshape(-1, 3).mean(axis=0)
        mgray = m.mean()
        scale = mgray / (m + 1e-9)
        img = np.clip(img * scale.reshape(1, 1, 3), 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    # Apply CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return gray

def compute_lbp_hist(gray, P=LBP_P, R=LBP_R):
    """Compute Local Binary Pattern histogram"""
    if gray is None:
        return None
        
    bins = P + 2
    lbp = local_binary_pattern(gray, P, R, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, bins))
    hist = hist.astype(np.float32)
    hist /= (hist.sum() + 1e-9)
    return hist

def extract_features(img_bgr):
    """Extract all features from an image"""
    if img_bgr is None:
        return [], None, None, None
        
    try:
        gray = preprocess(img_bgr)
        if gray is None:
            return [], None, None, None
            
        kp, des = sift.detectAndCompute(gray, None)
        
        if des is None or len(kp) == 0:
            return [], None, None, None
        
        # Apply RootSIFT normalization for SIFT descriptors
        if USE_SIFT and des is not None:
            des = des.astype(np.float32)
            # L1 normalize then square root (RootSIFT)
            des = des / (np.linalg.norm(des, ord=1, axis=1, keepdims=True) + 1e-9)
            des = np.sqrt(des)
        
        # Compute LBP histogram
        lbp = compute_lbp_hist(gray)
        
        # Compute CNN embedding if available
        emb = None
        if USE_CNN and cnn_embedder is not None:
            try:
                emb = cnn_embedder(img_bgr)
            except Exception:
                emb = None
        
        return kp, des, lbp, emb
        
    except Exception as e:
        st.error(f"Error extracting features: {e}")
        return [], None, None, None

# ----------------- Matching Functions -----------------
def match_descriptors(des_q, des_t):
    """Match descriptors between query and target images"""
    if des_q is None or des_t is None or len(des_q) == 0 or len(des_t) == 0:
        return []
    
    try:
        if USE_SIFT:
            # Use FLANN KDTree for SIFT
            index_params = dict(algorithm=1, trees=8)
            search_params = dict(checks=64)
            fl = cv2.FlannBasedMatcher(index_params, search_params)
            try:
                matches = fl.knnMatch(des_q.astype(np.float32), des_t.astype(np.float32), k=2)
            except Exception:
                # Fallback to BF matcher
                bf = cv2.BFMatcher()
                matches = bf.knnMatch(des_q, des_t, k=2)
        else:
            # ORB uses Hamming distance
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(des_q, des_t, k=2)
        
        # Apply ratio test (Lowe's ratio test)
        good = []
        for match_pair in matches:
            if len(match_pair) == 1:
                good.append(match_pair[0])
            elif len(match_pair) == 2:
                m, n = match_pair
                if m.distance < RATIO_TEST * n.distance:
                    good.append(m)
        
        return good
        
    except Exception as e:
        st.error(f"Error matching descriptors: {e}")
        return []

def chi_square_sim(a, b):
    """Calculate chi-square similarity between histograms"""
    if a is None or b is None:
        return 0.0
    return 1.0 / (1.0 + 0.5 * np.sum(((a - b)**2) / (a + b + 1e-9)))

def visualize_matches(img_q, kp_q, img_t, kp_t, matches, max_display=200):
    """Create visualization of feature matches"""
    if img_q is None or img_t is None or not matches:
        return None
        
    try:
        im_q = cv2.cvtColor(img_q, cv2.COLOR_BGR2RGB)
        im_t = cv2.cvtColor(img_t, cv2.COLOR_BGR2RGB)
        
        vis = cv2.drawMatches(im_q, kp_q, im_t, kp_t, matches[:max_display], None,
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        return vis
    except Exception as e:
        st.error(f"Error creating match visualization: {e}")
        return None

# ----------------- Enrollment Functions -----------------
def enroll_images(cow_id, uploaded_images):
    """Enroll new images for a cow ID"""
    if not cow_id or not uploaded_images:
        st.error("Please provide cow ID and upload images")
        return {}
        
    db = load_db()
    db.setdefault(cow_id, [])
    saved = 0
    
    progress_bar = st.progress(0)
    total_images = len(uploaded_images)
    
    for idx, uploaded_file in enumerate(uploaded_images):
        try:
            # Read and process image
            raw = uploaded_file.read()
            uploaded_file.seek(0)  # Reset file pointer for potential re-reading
            
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            img_np = np.array(img)[:, :, ::-1].copy()  # RGB -> BGR
            
            # Extract features
            kp, des, lbp, emb = extract_features(img_np)
            
            if des is None or len(kp) < 8:
                st.warning(f"Image {uploaded_file.name} has too few features ({len(kp)} keypoints). Skipping.")
                continue
            
            # Serialize features for storage
            features = serialize_features(kp, des, lbp, emb)
            
            # Save image file
            ts = int(time.time() * 1000)
            safe_filename = "".join(c for c in uploaded_file.name if c.isalnum() or c in '._-')
            filename = f"{cow_id}_{ts}_{safe_filename}"
            path = os.path.join(IMG_DIR, filename)
            
            # Save image
            Image.fromarray(img_np[:, :, ::-1]).save(path)
            
            # Add path to features and append to database
            features["path"] = path
            features["timestamp"] = ts
            db[cow_id].append(features)
            saved += 1
            
            progress_bar.progress((idx + 1) / total_images)
            
        except Exception as e:
            st.error(f"Error processing {uploaded_file.name}: {e}")
    
    # Save database
    if saved > 0:
        if save_db(db):
            st.success(f"Successfully enrolled {saved} images for cow ID: {cow_id}")
        else:
            st.error("Failed to save database")
    else:
        st.warning("No images were successfully processed")
    
    return db

# ----------------- Identification Functions -----------------
def identify_query(img_bgr, top_k=TOP_K):
    """Identify a cow from a query image"""
    db = load_db()
    if not db:
        return []
    
    # Extract query features
    kp_q, des_q, lbp_q, emb_q = extract_features(img_bgr)
    if des_q is None or len(kp_q) == 0:
        st.warning("Could not extract sufficient features from query image")
        return []
    
    results = []
    
    # Fast candidate retrieval via CNN embedding (if available)
    candidate_ids = list(db.keys())
    if USE_CNN and emb_q is not None:
        cow_embs = {}
        for cid, recs in db.items():
            embs = []
            for rec in recs:
                if rec.get('emb') is not None:
                    try:
                        emb_data = np.array(rec['emb'], dtype=np.float32)
                        embs.append(emb_data)
                    except Exception:
                        continue
            if embs:
                cow_embs[cid] = np.mean(embs, axis=0)
        
        if cow_embs:
            sims = []
            for cid, emb in cow_embs.items():
                try:
                    sim = np.dot(emb_q, emb)  # Cosine similarity (both are normalized)
                    sims.append((cid, sim))
                except Exception:
                    continue
            sims = sorted(sims, key=lambda x: x[1], reverse=True)
            candidate_ids = [c for c, _ in sims[:top_k * 2]]  # Get more candidates for refinement
    
    # Evaluate candidates
    for cid in candidate_ids:
        total_votes = 0
        best_inlier_ratio = 0.0
        best_lbp = 0.0
        best_vis = None
        valid_comparisons = 0
        
        # Compare query against each enrollment image
        for rec in db[cid]:
            try:
                # Deserialize features
                kp_t, des_t, lbp_t, emb_t = deserialize_features(rec)
                
                if des_t is None or len(kp_t) == 0:
                    continue
                
                # Load target image for visualization (handle legacy records without path)
                img_t = None
                img_path = rec.get('path')
                if img_path and os.path.exists(img_path):
                    img_t = cv2.imread(img_path)
                
                # Match descriptors
                matches = match_descriptors(des_q, des_t)
                votes = len(matches)
                total_votes = max(total_votes, votes)
                
                # Geometric verification using homography
                inlier_ratio = 0.0
                if len(matches) >= 4:
                    pts_q = []
                    pts_t = []
                    for m in matches:
                        if m.queryIdx < len(kp_q) and m.trainIdx < len(kp_t):
                            pts_q.append(kp_q[m.queryIdx].pt)
                            pts_t.append(kp_t[m.trainIdx].pt)
                    
                    if len(pts_q) >= 4:
                        try:
                            H, mask = cv2.findHomography(np.float32(pts_t), np.float32(pts_q), 
                                                       cv2.RANSAC, 5.0)
                            if mask is not None:
                                inlier_ratio = int(mask.sum()) / len(mask)
                        except Exception:
                            inlier_ratio = 0.0
                
                best_inlier_ratio = max(best_inlier_ratio, inlier_ratio)
                
                # LBP texture similarity
                if lbp_q is not None and lbp_t is not None:
                    lbp_sim = chi_square_sim(lbp_q, lbp_t)
                    best_lbp = max(best_lbp, lbp_sim)
                
                # Create visualization for best match
                if votes > 8 and best_vis is None and img_t is not None:
                    best_vis = visualize_matches(img_bgr, kp_q, img_t, kp_t, matches)
                
                valid_comparisons += 1
                    
            except Exception as e:
                st.warning(f"Error processing record for cow {cid}: {e}")
                continue
        
        # Calculate fused score only if we had valid comparisons
        if valid_comparisons > 0:
            vote_norm = total_votes / (SIFT_FEATURES + 1.0)
            score = 0.5 * best_inlier_ratio + 0.35 * vote_norm + 0.15 * best_lbp
            
            results.append({
                'cow_id': cid,
                'votes': total_votes,
                'inlier': best_inlier_ratio,
                'lbp': best_lbp,
                'score': score,
                'vis': best_vis,
                'comparisons': valid_comparisons
            })
    
    # Sort by score and return top k
    results = sorted(results, key=lambda x: x['score'], reverse=True)
    return results[:top_k]

# ----------------- Streamlit UI -----------------
def main():
    
    st.title("🐄 Cow Muzzle Identification System")
    st.markdown("Advanced computer vision system for identifying cows based on their unique muzzle patterns.")
    
    # Sidebar configuration
    st.sidebar.title("⚙️ Settings")
    
    # Display system capabilities
    st.sidebar.subheader("System Status")
    if USE_SIFT:
        st.sidebar.success("✅ SIFT Features")
    else:
        st.sidebar.info("ℹ️ ORB Features (SIFT unavailable)")
    
    if USE_CNN:
        st.sidebar.success("✅ CNN Embeddings")
    else:
        st.sidebar.info("ℹ️ CNN Embeddings unavailable")
    
    # Global settings
    global TARGET_SCORE_ACCEPT, TOP_K
    TARGET_SCORE_ACCEPT = st.sidebar.slider(
        "Acceptance Threshold", 
        min_value=0.1, 
        max_value=1.0, 
        value=TARGET_SCORE_ACCEPT, 
        step=0.05,
        help="Minimum score for positive identification"
    )
    TOP_K = st.sidebar.slider(
        "Top K Results", 
        min_value=1, 
        max_value=10, 
        value=TOP_K,
        help="Number of top matches to display"
    )
    
    # Load database stats
    db = load_db()
    total_cows = len(db)
    total_images = sum(len(records) for records in db.values())
    
    st.sidebar.subheader("Database Statistics")
    st.sidebar.metric("Enrolled Cows", total_cows)
    st.sidebar.metric("Total Images", total_images)
    
    if total_images > 0:
        avg_images = total_images / total_cows if total_cows > 0 else 0
        st.sidebar.metric("Avg Images/Cow", f"{avg_images:.1f}")
    
    # Main interface tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Identify", "📝 Enroll", "📊 Database"])
    
    with tab1:
        st.header("Identify Cow")
        st.markdown("Upload an image of a cow's muzzle to identify which cow it belongs to.")
        
        if total_cows == 0:
            st.warning("⚠️ No cows enrolled yet. Please use the Enroll tab to add some cows first!")
        else:
            uploaded_file = st.file_uploader(
            "Choose a cow muzzle image", 
            type=['jpg', 'jpeg', 'png'],
            help="Upload a clear image of the cow's muzzle for best results"
            )
            
            if uploaded_file is not None:
                # Display uploaded image
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.subheader("📷 Query Image")
                    image = Image.open(uploaded_file)
                    st.image(image, caption="Uploaded Image")#, use_container_width=True)
                    
                    # Show image info
                    st.caption(f"Image size: {image.size[0]}×{image.size[1]} pixels")
                
                with col2:
                    st.subheader("🔍 Identification Results")
                    
                    # Process identification
                    with st.spinner("🔄 Analyzing image features..."):
                        img_np = np.array(image)[:, :, ::-1].copy()  # RGB -> BGR
                        results = identify_query(img_np, top_k=TOP_K)
                    
                    if not results:
                        st.warning("❌ No matches found. The cow might not be in the database.")
                        st.info("💡 Try enrolling this cow if it's a new individual.")
                    else:
                        st.success(f"✅ Found {len(results)} potential matches")
                        
                        for i, result in enumerate(results):
                            score = result['score']
                            cow_id = result['cow_id']
                            
                            # Create expandable result section
                            with st.expander(f"Match #{i+1}: Cow {cow_id} (Score: {score:.3f})", expanded=(i==0)):
                                # Color code based on score
                                if score >= TARGET_SCORE_ACCEPT:
                                    st.success(f"🎯 **Strong Match: Cow {cow_id}**")
                                else:
                                    st.info(f"🤔 **Possible Match: Cow {cow_id}**")
                                
                                # Show detailed metrics
                                col_a, col_b, col_c, col_d = st.columns(4)
                                col_a.metric("Overall Score", f"{score:.3f}")
                                col_b.metric("Feature Matches", result['votes'])
                                col_c.metric("Geometric Consistency", f"{result['inlier']:.3f}")
                                col_d.metric("Texture Similarity", f"{result['lbp']:.3f}")
                                
                                # Show match visualization if available
                                if result['vis'] is not None:
                                    st.subheader("🔗 Feature Matches Visualization")
                                    st.image(result['vis'], caption=f"Feature correspondences with Cow {cow_id}")
                                    st.caption("Lines connect matching features between query (left) and database (right) images")
                                
                                # Show confidence level
                                confidence_level = "High" if score >= 0.7 else "Medium" if score >= 0.4 else "Low"
                                st.info(f"Confidence Level: {confidence_level}")
    
    with tab2:
        st.header("Enroll New Cow")
        st.markdown("Add images for a new cow or expand the dataset for an existing cow.")
        st.info("✅ Enrollment tab is working!")
        
        # Instructions
        with st.expander("📋 Enrollment Guidelines", expanded=False):
            st.markdown("""
            **For best results:**
            - Use clear, well-lit images of the cow's muzzle
            - Capture from different angles if possible
            - Ensure the muzzle pattern is clearly visible
            - Upload multiple images (3-5 recommended) per cow
            - Use consistent lighting conditions
            """)
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            cow_id = st.text_input(
                "Cow ID", 
                placeholder="Enter unique identifier (e.g., COW001)",
                help="Use a unique identifier for this cow"
            )
            
            # Show existing cow IDs for reference
            try:
                if db and len(db) > 0:
                    st.subheader("Existing Cow IDs")
                    for existing_id in sorted(db.keys()):
                        img_count = len(db[existing_id])
                        st.text(f"• {existing_id} ({img_count} images)")
                else:
                    st.info("No cows enrolled yet")
            except Exception as e:
                st.warning(f"Database access issue: {e}")
        
        with col2:
            uploaded_files = st.file_uploader(
                "Choose cow muzzle images", 
                type=['jpg', 'jpeg', 'png'], 
                accept_multiple_files=True,
                help="Select one or more images of the cow's muzzle"
            )
            
            if uploaded_files:
                st.success(f"📁 {len(uploaded_files)} files selected")
                
                # Preview uploaded images
                if len(uploaded_files) <= 4:  # Only show preview for reasonable number of files
                    cols = st.columns(min(len(uploaded_files), 4))
                    for i, file in enumerate(uploaded_files):
                        try:
                            img = Image.open(file)
                            cols[i % 4].image(img, caption=file.name, use_container_width=True)
                            file.seek(0)  # Reset file pointer
                        except Exception:
                            cols[i % 4].error(f"Error loading {file.name}")
        
        # Enrollment button
        if st.button("🚀 Enroll Images", type="primary", disabled=not (cow_id and uploaded_files)):
            if not cow_id.strip():
                st.error("❌ Please enter a valid Cow ID")
            elif not uploaded_files:
                st.error("❌ Please upload at least one image")
            else:
                with st.spinner("🔄 Processing and enrolling images..."):
                    enroll_images(cow_id.strip(), uploaded_files)
                st.rerun()
    
    with tab3:
        st.header("Database Overview")
        
        if not db:
            st.info("📭 No cows enrolled yet. Use the Enroll tab to add some!")
        else:
            # Database summary
            st.subheader("📊 Database Summary")
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Cows", total_cows)
            col2.metric("Total Images", total_images)
            col3.metric("Avg Images/Cow", f"{total_images/total_cows:.1f}")
            
            st.divider()
            
            # Show individual cow records
            st.subheader("🐄 Individual Cow Records")
            for cow_id, records in sorted(db.items()):
                with st.expander(f"🐄 Cow {cow_id} ({len(records)} images)", expanded=False):
                    if records:
                        # Show images in a grid
                        cols = st.columns(min(len(records), 4))
                        for i, record in enumerate(records):
                            col_idx = i % 4
                            try:
                                if os.path.exists(record['path']):
                                    img = Image.open(record['path'])
                                    cols[col_idx].image(
                                        img, 
                                        caption=f"Image {i+1}", 
                                        use_container_width=True
                                    )
                                    # Show image info
                                    if 'timestamp' in record:
                                        date_str = time.strftime('%Y-%m-%d %H:%M', 
                                                               time.localtime(record['timestamp']/1000))
                                        cols[col_idx].caption(f"Added: {date_str}")
                                else:
                                    cols[col_idx].error(f"❌ Image {i+1} not found")
                            except Exception as e:
                                cols[col_idx].error(f"❌ Error loading image {i+1}: {e}")
                    else:
                        st.warning("No images found for this cow")
            
            st.divider()
            
            # Database management
            st.subheader("🔧 Database Management")
            st.warning("⚠️ These operations are irreversible!")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("🗑️ Clear Database", type="secondary"):
                    if st.checkbox("⚠️ I understand this will delete all enrolled cows and images"):
                        try:
                            # Remove database file
                            if os.path.exists(DB_PATH):
                                os.remove(DB_PATH)
                            
                            # Clear image directory
                            if os.path.exists(IMG_DIR):
                                for filename in os.listdir(IMG_DIR):
                                    file_path = os.path.join(IMG_DIR, filename)
                                    if os.path.isfile(file_path):
                                        os.remove(file_path)
                            
                            st.success("✅ Database cleared successfully!")
                            time.sleep(1)  # Brief pause before rerun
                            st.rerun()
                        except Exception as e:
                            st.error(f"❌ Error clearing database: {e}")
            
            with col2:
                # Export database info
                if st.button("📊 Export Database Info"):
                    export_data = {
                        "total_cows": total_cows,
                        "total_images": total_images,
                        "cows": {cow_id: len(records) for cow_id, records in db.items()}
                    }
                    st.json(export_data)

if __name__ == "__main__":
    main()
