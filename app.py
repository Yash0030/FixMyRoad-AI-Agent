from datetime import datetime
from functools import wraps
from math import atan2, cos, radians, sin, sqrt
import os
import tempfile

from apscheduler.schedulers.background import BackgroundScheduler
from bson.objectid import ObjectId
import cloudinary
import cloudinary.uploader
import cv2
from dotenv import load_dotenv
from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from flask_bcrypt import Bcrypt
import joblib
import numpy as np
from pymongo import MongoClient
from roboflow import Roboflow
import supervision as sv

from ai_agents_langgraph import get_agent_executor

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --------------------- Global Variables & Lazy Resource Loaders --------------------------------

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-change-me")
bcrypt = Bcrypt(app)

app.config["ALLOWED_EXTENSIONS"] = {"jpg", "jpeg", "png", "gif", "webp", "avif"}

_mongo_client = None
_roboflow_model = None
_bridge_artifacts = None
_cloudinary_configured = False


def configure_cloudinary():
    """Configure Cloudinary lazily from environment variables."""
    global _cloudinary_configured
    if _cloudinary_configured:
        return
    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME", "")
    api_key = os.getenv("CLOUDINARY_API_KEY", "")
    api_secret = os.getenv("CLOUDINARY_API_SECRET", "")
    if not all([cloud_name, api_key, api_secret]):
        raise RuntimeError("Cloudinary credentials are not configured in environment variables.")
    cloudinary.config(cloud_name=cloud_name, api_key=api_key, api_secret=api_secret)
    _cloudinary_configured = True


def get_pothole_model():
    """Lazily initialize the Roboflow pothole detection model."""
    global _roboflow_model
    if _roboflow_model is None:
        api_key = os.getenv("ROBOFLOW_API_KEY", "")
        if not api_key:
            raise RuntimeError("ROBOFLOW_API_KEY environment variable is not configured.")
        rf = Roboflow(api_key=api_key)
        project_slug = os.getenv("ROBOFLOW_PROJECT", "pothole-detection-i00zy")
        version = int(os.getenv("ROBOFLOW_VERSION", "2"))
        project = rf.workspace().project(project_slug)
        _roboflow_model = project.version(version).model
    return _roboflow_model


def get_collections():
    """Lazily initialize MongoDB client and return users, complaints, and resolved collections."""
    global _mongo_client
    if _mongo_client is None:
        mongodb_uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
        if not mongodb_uri:
            raise RuntimeError("MONGODB_URI environment variable is not configured.")
        _mongo_client = MongoClient(mongodb_uri)

    db = _mongo_client[os.getenv("DB_NAME", "pothole_app")]
    return (
        db["users"],
        db[os.getenv("COMPLAINT_COLLECTION", "complaints")],
        db[os.getenv("RESOLVED_COLLECTION", "resolved_complaints")],
    )


def get_bridge_artifacts():
    """Lazily load serialized bridge lifespan prediction model and encoders."""
    global _bridge_artifacts
    if _bridge_artifacts is None:
        models_dir = os.path.join(BASE_DIR, "models")
        _bridge_artifacts = (
            joblib.load(os.path.join(models_dir, "bridge_life_model.pkl")),
            joblib.load(os.path.join(models_dir, "scaler.pkl")),
            joblib.load(os.path.join(models_dir, "material_encoder.pkl")),
            joblib.load(os.path.join(models_dir, "maintenance_level_encoder.pkl")),
            joblib.load(os.path.join(models_dir, "environmental_conditions_encoder.pkl")),
            joblib.load(os.path.join(models_dir, "cracks_detected_encoder.pkl")),
        )
    return _bridge_artifacts


# --------------------- functions --------------------------------

def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def calculate_distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians,[float(lat1), float(lon1), float(lat2), float(lon2)])
    # Haversine formula
    dlon = lon2-lon1
    dlat = lat2-lat1
    a = sin(dlat/2)**2+cos(lat1)*cos(lat2)*sin(dlon/2)**2
    c = 2*atan2(sqrt(a),sqrt(1-a))
    radius = 6371000 
    distance = radius*c
    return distance 


# --------------------- Endpoint Routing --------------------------------

@app.route('/')
def home():
    return render_template('home.html', user=session.get('user'),first_name=session.get('first_name'))

@app.route('/file_complaint')
@login_required
def file_complaint():
    return render_template('file_complaint.html')


@app.route('/view_complaints')
@login_required
def view_complaints():
    _, complaints_collection, _ = get_collections()
    all_complaints = list(complaints_collection.find({}))
    current_user = session['user']
    
    for complaint in all_complaints:
        if current_user in complaint.get('upvoted_by', []):
            complaint['user_vote'] = 'up'
        elif current_user in complaint.get('downvoted_by', []):
            complaint['user_vote'] = 'down'
        else:
            complaint['user_vote'] = None
            
    return render_template('view_complaints.html', complaints=all_complaints)



@app.route('/your_complaint_status')
@login_required
def your_complaint_status():
    users_collection, complaints_collection, resolved_complaints_collection = get_collections()
    user_email = session.get('user')
    user = users_collection.find_one({"email": user_email})
    
    if not user:
        return redirect(url_for('home'))
    active_complaints = list(complaints_collection.find({"user_email": user_email}))
    resolved_complaints = list(resolved_complaints_collection.find({"user_email": user_email}))
    
    complaints_count = len(active_complaints) + len(resolved_complaints)
    resolved_count = len(resolved_complaints)
    pending_count = 0
    for complaint in active_complaints:
        if complaint.get('complaint_approved_by_admin', False):
            pending_count += 1
    
    return render_template(
        'your_complaint_status.html',
        user=user,
        active_complaints=active_complaints,
        resolved_complaints=resolved_complaints,
        complaints_count=complaints_count,
        resolved_count=resolved_count,
        pending_count=pending_count
    )

@app.route('/predict-bridge', methods=['GET', 'POST'])
def predict_bridge():
    prediction = None
    error = None
    if request.method == 'POST':
        try:
            model1, scaler, le_material, le_maintenance, le_environment, le_cracks = get_bridge_artifacts()
            age = int(request.form['age'])
            material = le_material.transform([request.form['material']])[0]
            span = float(request.form['span_length'])
            traffic = int(request.form['traffic_load'])
            maintenance = le_maintenance.transform([request.form['maintenance_level']])[0]
            environment = le_environment.transform([request.form['environmental_conditions']])[0]
            cracks = le_cracks.transform([request.form['cracks_detected']])[0]
            corrosion = int(request.form['corrosion_level'])

            features = np.array([[age, material, span, traffic, maintenance, environment, cracks, corrosion]])
            scaled = scaler.transform(features)
            predicted = model1.predict(scaled)[0]
            prediction = f"{predicted:.2f} years"
        except (KeyError, ValueError) as exc:
            error = f"Invalid bridge parameters: {exc}"
            return render_template("predict_bridge.html", prediction=None, error=error), 400

    return render_template("predict_bridge.html", prediction=prediction, error=error)

@app.route('/upvote/<complaint_id>', methods=['POST'])
@login_required
def upvote_complaint(complaint_id):
    _, complaints_collection, _ = get_collections()
    current_user = session['user']
    complaint = complaints_collection.find_one({'_id': ObjectId(complaint_id)})

    if complaint:
        upvoted_by = complaint.get('upvoted_by', [])
        downvoted_by = complaint.get('downvoted_by', [])
        
        if current_user in upvoted_by:
            complaints_collection.update_one(
                {'_id': ObjectId(complaint_id)},
                {
                    '$inc': {'upvotes': -1},
                    '$pull': {'upvoted_by': current_user}
                }
            )

        elif current_user in downvoted_by:
            complaints_collection.update_one(
                {'_id': ObjectId(complaint_id)},
                {
                    '$inc': {'upvotes': 1, 'downvotes': -1},
                    '$pull': {'downvoted_by': current_user},
                    '$push': {'upvoted_by': current_user}
                }
            )

        else:
            complaints_collection.update_one(
                {'_id': ObjectId(complaint_id)},
                {
                    '$inc': {'upvotes': 1},
                    '$push': {'upvoted_by': current_user}
                }
            )
        
        updated_complaint = complaints_collection.find_one({'_id': ObjectId(complaint_id)})
        
        pothole_count = updated_complaint.get('pothole_count', 0)
        normalized_area = updated_complaint.get('normalized_area', 0)
        upvotes = updated_complaint.get('upvotes', 0)
        downvotes = updated_complaint.get('downvotes', 0)
        
        priority=10*pothole_count+3*normalized_area+5*upvotes-5*downvotes
        
        complaints_collection.update_one(
            {'_id': ObjectId(complaint_id)},
            {'$set': {'priority': priority}}
        )
    
    if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
        updated_complaint = complaints_collection.find_one({'_id': ObjectId(complaint_id)})
        return jsonify({
            'upvotes': updated_complaint.get('upvotes', 0),
            'downvotes': updated_complaint.get('downvotes', 0),
            'priority': updated_complaint.get('priority', 0),
            'user_vote': 'up' if current_user in updated_complaint.get('upvoted_by', []) else None
        })
    else:
        return redirect(url_for('view_complaints'))


@app.route('/downvote/<complaint_id>', methods=['POST'])
@login_required
def downvote_complaint(complaint_id):
    _, complaints_collection, _ = get_collections()
    current_user = session['user']
    complaint = complaints_collection.find_one({'_id': ObjectId(complaint_id)})

    if complaint:
        upvoted_by = complaint.get('upvoted_by', [])
        downvoted_by = complaint.get('downvoted_by', [])
        
        if current_user in downvoted_by:
            complaints_collection.update_one(
                {'_id': ObjectId(complaint_id)},
                {
                    '$inc': {'downvotes': -1},
                    '$pull': {'downvoted_by': current_user}
                }
            )
        elif current_user in upvoted_by:
            complaints_collection.update_one(
                {'_id': ObjectId(complaint_id)},
                {
                    '$inc': {'downvotes': 1, 'upvotes': -1},
                    '$pull': {'upvoted_by': current_user},
                    '$push': {'downvoted_by': current_user}
                }
            )
        else:
            complaints_collection.update_one(
                {'_id': ObjectId(complaint_id)},
                {
                    '$inc': {'downvotes': 1},
                    '$push': {'downvoted_by': current_user}
                }
            )
        
        updated_complaint = complaints_collection.find_one({'_id': ObjectId(complaint_id)})
        pothole_count = updated_complaint.get('pothole_count', 0)
        normalized_area = updated_complaint.get('normalized_area', 0)
        upvotes = updated_complaint.get('upvotes', 0)
        downvotes = updated_complaint.get('downvotes', 0)
        
        priority = 10 * pothole_count + 3 * normalized_area + 5 * upvotes - 5 * downvotes
        complaints_collection.update_one(
            {'_id': ObjectId(complaint_id)},
            {'$set': {'priority': priority}}
        )
    
    if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
        updated_complaint = complaints_collection.find_one({'_id': ObjectId(complaint_id)})
        return jsonify({
            'upvotes': updated_complaint.get('upvotes', 0),
            'downvotes': updated_complaint.get('downvotes', 0),
            'priority': updated_complaint.get('priority', 0),
            'user_vote': 'down' if current_user in updated_complaint.get('downvoted_by', []) else None
        })
    else:
        return redirect(url_for('view_complaints'))


@app.route('/submit_complaint', methods=['POST'])
@login_required
def submit_complaint():
    _, complaints_collection, _ = get_collections()
    image = request.files.get('image')
    description = request.form.get('description')
    contact = request.form.get('contact')
    latitude = request.form.get('latitude')
    longitude = request.form.get('longitude')
    image_url = "no_image.jpg"
    validated_by_model = 0
    pothole_count = 0
    normalized_area = 0

    try:
        lat_val = float(latitude)
        lng_val = float(longitude)
    except (TypeError, ValueError):
        return render_template(
            'file_complaint.html',
            error="Please provide valid numeric latitude and longitude coordinates.",
        ), 400

    # Check for nearby existing complaints
    threshold_distance = 5
    existing_complaints = list(complaints_collection.find())
    for complaint in existing_complaints:
        if 'latitude' in complaint and 'longitude' in complaint:
            existing_lat = complaint['latitude']
            existing_lng = complaint['longitude']
            distance = calculate_distance(lat_val, lng_val, float(existing_lat), float(existing_lng))
            if distance <= threshold_distance:
                return render_template('file_complaint.html',
                    error="A similar complaint already exists within 5 meters of this location. Please check the community section to upvote it for faster action.",
                    redirect_to_community=True)

    if image and image.filename != '' and allowed_file(image.filename):
        filepath = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=image.filename) as temp_img:
                image.save(temp_img.name)
                filepath = temp_img.name

            # Upload to Cloudinary
            configure_cloudinary()
            upload_result = cloudinary.uploader.upload(filepath)
            image_url = upload_result['secure_url']
            print(f"Image uploaded to Cloudinary: {image_url}")

            # Model prediction
            model = get_pothole_model()
            result = model.predict(filepath).json()
            predictions = result.get("predictions", [])
            if not predictions:
                return render_template('file_complaint.html',
                    error="No potholes detected in the image. Please submit a clearer image showing the pothole.")

            min_confidence = 0.5
            xyxy, confidences, class_ids = [], [], []

            for pred in predictions:
                if pred.get("confidence", 0) >= min_confidence and pred.get("class") == "pothole":
                    x, y, w, h = pred["x"], pred["y"], pred["width"], pred["height"]
                    x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
                    xyxy.append([x1, y1, x2, y2])
                    confidences.append(pred["confidence"])
                    class_ids.append(0)

            if not xyxy:
                return render_template('file_complaint.html',
                    error="No valid pothole detections in the image. Please ensure the pothole is clearly visible and try again.")

            try:
                xyxy = np.array(xyxy)
                confidences = np.array(confidences)
                class_ids = np.array(class_ids)

                if xyxy.shape[1] != 4:
                    return render_template('file_complaint.html',
                        error="Error processing image dimensions. Please try a different image.")

                detections = sv.Detections(xyxy=xyxy, confidence=confidences, class_id=class_ids)
                potholes = detections[detections.class_id == 0]
                pothole_count = len(potholes)

                if pothole_count == 0:
                    return render_template('file_complaint.html',
                        error="Our system couldn't confirm any potholes in your image. Please submit a clearer photo.")

                bounding_boxes = potholes.xyxy
                areas = (bounding_boxes[:, 2] - bounding_boxes[:, 0]) * (bounding_boxes[:, 3] - bounding_boxes[:, 1])
                total_area = float(np.sum(areas))

                img = cv2.imread(filepath)
                image_height, image_width = img.shape[:2]
                image_area = image_height * image_width
                normalized_area = total_area / image_area

                validated_by_model = 1

            except Exception as e:
                print(f"Error processing detections: {e}")
                return render_template('file_complaint.html',
                    error="Error processing image data. Please try a different image or angle.")

        except Exception as e:
            print(f"Error processing image: {e}")
            return render_template('file_complaint.html',
                error="Error processing uploaded image. Please try again with a different photo.")
        finally:
            if filepath and os.path.exists(filepath):
                try:
                    os.unlink(filepath)
                except OSError:
                    pass
    else:
        print("No valid image uploaded or image format not allowed")
        return render_template('file_complaint.html',
            error="Please upload a valid image file (JPG, PNG, or JPEG).")

    if image and image.filename != '' and validated_by_model == 0:
        return render_template('file_complaint.html',
            error="We couldn't validate any potholes in your image. Please submit a clearer photo that shows the pothole damage.")

    priority = 10 * pothole_count + 3 * normalized_area

    complaint = {
        'user_email': session['user'],
        'image': image_url,
        'description': description,
        'contact': contact,
        'latitude': latitude,
        'longitude': longitude,
        'status': "Complaint Registered (Unverified)" if validated_by_model == 0 else "Complaint Registered (Verified)",
        'priority': priority,
        'upvotes': 0,
        'downvotes': 0,
        'upvoted_by': [],
        'downvoted_by': [],
        'validated_by_model': validated_by_model,
        'pothole_count': pothole_count,
        'normalized_area': normalized_area,
        'complaint_approved_by_admin': False,
        'complaint_resolved': False,
        'submission_date': datetime.now()
    }

    if pothole_count > 0:
        complaints_collection.insert_one(complaint)
        print("Complaint Added:", complaint)
        flash("Your pothole complaint has been successfully submitted!", "success")
        return redirect(url_for('home'))
    else:
        return render_template('file_complaint.html',
            error="Invalid submission: No potholes detected in the image. Please try a clearer photo.")

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        users_collection, _, _ = get_collections()
        first_name = request.form['first_name']
        last_name = request.form['last_name']
        email = request.form['email']
        password = bcrypt.generate_password_hash(request.form['password']).decode('utf-8')

        if users_collection.find_one({'email': email}):
            return render_template('register.html', error="User already exists!")

        users_collection.insert_one({
            'first_name': first_name,
            'last_name': last_name,
            'email': email,
            'password': password
        })

        return redirect(url_for('login'))
    
    return render_template('register.html')




@app.route('/view_on_map')
@login_required
def view_on_map():
    _, complaints_collection, _ = get_collections()
    # Get only complaints that are verified by ML
    verified_complaints = list(complaints_collection.find({"validated_by_model": 1}))
    
    # Format complaints for JavaScript consumption
    map_complaints = []
    for complaint in verified_complaints:
        # Calculate severity level based on priority
        priority = complaint.get('priority', 0)
        if priority > 100:
            severity = "severe"
        elif priority > 50:
            severity = "medium"
        else:
            severity = "low"
            
        map_complaints.append({
            'id': str(complaint['_id']),
            'latitude': complaint.get('latitude'),
            'longitude': complaint.get('longitude'),
            'description': complaint.get('description', ''),
            'image': complaint.get('image', ''),
            'pothole_count': complaint.get('pothole_count', 0),
            'severity': severity,
            'submission_date': complaint.get('submission_date').strftime('%Y-%m-%d %H:%M') if complaint.get('submission_date') else 'Unknown',
            'status': complaint.get('status', '')
        })
    
    return render_template('view_on_map.html', complaints=map_complaints)


@app.route('/admin/resolved')
def admin_resolved():
    if not session.get('is_admin', False):
        return redirect(url_for('login'))

    _, _, resolved_complaints_collection = get_collections()
    resolved = list(resolved_complaints_collection.find().sort("resolution_date", -1))
    
    return render_template('admin_resolved.html', resolved_complaints=resolved)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        users_collection, _, _ = get_collections()
        email = request.form['email']
        password = request.form['password']

        admin_email = os.getenv("ADMIN_EMAIL", "")
        admin_password = os.getenv("ADMIN_PASSWORD", "")
        if admin_email and admin_password and email == admin_email and password == admin_password:
            session['user'] = email
            session['is_admin'] = True
            session['first_name'] = "Admin"
            return redirect(url_for('admin_dashboard'))
        
        user = users_collection.find_one({'email': email})
        if user and bcrypt.check_password_hash(user['password'], password):
            session['user'] = email
            session['is_admin'] = False
            session['first_name'] = user.get('first_name', '')  
            return redirect(url_for('home'))
        else:
            return render_template('login.html', error="Invalid Credential")
    
    return render_template('login.html')


@app.route('/admin/dashboard')
def admin_dashboard():
    if not session.get('is_admin', False):
        return redirect(url_for('login'))

    users_collection, complaints_collection, resolved_complaints_collection = get_collections()
    total_users = users_collection.count_documents({})
    verified_requests = complaints_collection.count_documents({"validated_by_model": 1})
    approved_requests = complaints_collection.count_documents({"complaint_approved_by_admin": True})
    resolved_requests = resolved_complaints_collection.count_documents({})

    complaints = list(complaints_collection.find().sort("priority", -1))
    
    return render_template('admin_home.html', 
                          total_users=total_users,
                          verified_requests=verified_requests,
                          approved_requests=approved_requests,
                          resolved_requests=resolved_requests,
                          complaints=complaints)

@app.route('/admin/update_complaint', methods=['POST'])
def update_complaint():
    if not session.get('is_admin', False):
        return jsonify({"success": False, "message": "Unauthorized"}), 401

    _, complaints_collection, resolved_complaints_collection = get_collections()
    complaint_id = request.form.get('complaint_id')
    action_type = request.form.get('action_type')
    
    try:
        complaint = complaints_collection.find_one({"_id": ObjectId(complaint_id)})
        if not complaint:
            return jsonify({"success": False, "message": "Complaint not found"}), 404
        if action_type == 'approve':
            complaints_collection.update_one(
                {"_id": ObjectId(complaint_id)},
                {"$set": {
                    "complaint_approved_by_admin": True,
                    "status": "Approved by Admin",
                    "approval_date": datetime.now()
                }}
            )
            
        elif action_type == 'reject':
            complaints_collection.delete_one({"_id": ObjectId(complaint_id)})
            
        elif action_type == 'resolve':
            complaint["resolution_date"] = datetime.now()
            complaint["status"] = "Resolved"
            resolved_complaints_collection.insert_one(complaint)
            complaints_collection.delete_one({"_id": ObjectId(complaint_id)})
            
        return jsonify({"success": True})
        
    except Exception as e:
        print(f"Error processing complaint action: {e}")
        return jsonify({"success": False, "message": str(e)}), 500



@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))

@app.route('/trigger_ai_agent', methods=['POST'])
def trigger_ai_agent():
    if not session.get('is_admin', False):
        return redirect(url_for('login'))

    template = """Dear Sir/Madam,

A new pothole complaint has been registered in our system.

Details:
- Complainant Name: {name}
- Email: {email}
- Contact: {contact}
- Address (Coordinates): {address}

Please take necessary action.

Thank you,
Pothole Management System"""

    result = get_agent_executor().invoke({"template": template, "skip_email": False})
    flash("AI Agent executed: " + result.get("status", "done"))
    return redirect(url_for('admin_dashboard'))

def run_agent_2():
    print("[Agent 2] Checking for complaint replies...")
    get_agent_executor().invoke({
        "template": "",
        "skip_email": True  # prevent email sending
    })



if __name__ == "__main__":
    if not hasattr(app, 'scheduler_started'):  # Prevent multiple schedulers
        scheduler = BackgroundScheduler()
        scheduler.add_job(func=run_agent_2, trigger="interval", seconds=60)
        scheduler.start()
        app.scheduler_started = True  # Mark scheduler as started

    app.run(debug=True, use_reloader=False)  # Disable auto-reloader


