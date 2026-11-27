import io
import os
import glob
from app import app

def get_sample_image(folder_path):
    files = glob.glob(os.path.join(folder_path, '*.*'))
    valid_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not valid_files:
        raise FileNotFoundError(f"No sample images found in {folder_path}")
    return valid_files[0]

def run_tests():
    client = app.test_client()

    tumor_img_path = os.path.join('upload', 'Brain Tumor', 'Te-gl_0010.jpg')
    normal_img_path = os.path.join('upload', 'Normal', 'MR0003 (4).jpg')
    if not os.path.exists(tumor_img_path):
        tumor_img_path = get_sample_image('upload/Brain Tumor')
    if not os.path.exists(normal_img_path):
        normal_img_path = get_sample_image('upload/Normal')

    print(f'=== Test 1: Upload Brain Tumor Image (Form) using {tumor_img_path} ===')
    with open(tumor_img_path, 'rb') as f:
        data = {'imagefile': (io.BytesIO(f.read()), os.path.basename(tumor_img_path))}
        r = client.post('/upload', data=data, content_type='multipart/form-data')
    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    html = r.get_data(as_text=True)
    assert 'Abnormality Detected' in html, 'Expected Abnormality Detected in HTML'
    assert 'Brain Tumor' in html, 'Expected Brain Tumor in HTML'
    assert 'data:image/png;base64,' in html, 'Expected base64 image in HTML'
    assert 'Tumor Focus (Red)' in html, 'Expected Grad-CAM red focus button in HTML'
    assert 'GRAD-CAM: TUMOR AREA LOCALIZED (RED)' in html, 'Expected Grad-CAM localized tumor tag in HTML'
    print('Test 1 Passed: Tumor image correctly classified with Grad-CAM red localization in HTML!')

    print(f'=== Test 2: Upload Normal Image (Form) using {normal_img_path} ===')
    with open(normal_img_path, 'rb') as f:
        data = {'imagefile': (io.BytesIO(f.read()), os.path.basename(normal_img_path))}
        r = client.post('/upload', data=data, content_type='multipart/form-data')
    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    html = r.get_data(as_text=True)
    assert 'No Tumor Detected' in html, 'Expected No Tumor Detected in HTML'
    assert 'Normal' in html, 'Expected Normal in HTML'
    print('Test 2 Passed: Normal image correctly classified in HTML!')

    print('=== Test 3: API Predict Tumor (JSON) with Grad-CAM ===')
    with open(tumor_img_path, 'rb') as f:
        data = {'file': (io.BytesIO(f.read()), os.path.basename(tumor_img_path))}
        r = client.post('/api/predict', data=data, content_type='multipart/form-data', headers={'Accept': 'application/json'})
    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    res = r.get_json()
    assert res['success'] == True
    assert res['is_tumor'] == True
    assert 'Brain Tumor' in res['prediction']
    assert res.get('gradcam_red') is not None, 'Expected gradcam_red in JSON response'
    assert res.get('localization') is not None, 'Expected localization in JSON response'
    print(f"Test 3 Passed! API JSON response: {res['prediction']} ({res['confidence']}%)")
    print(f"  Grad-CAM localized tumor region: {res['localization'].get('quadrant')} (Peak: {res['localization'].get('max_activation')})")

    print('=== Test 4: API Predict Normal (JSON) ===')
    with open(normal_img_path, 'rb') as f:
        data = {'file': (io.BytesIO(f.read()), os.path.basename(normal_img_path))}
        r = client.post('/api/predict', data=data, content_type='multipart/form-data', headers={'Accept': 'application/json'})
    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    res = r.get_json()
    assert res['success'] == True
    assert res['is_tumor'] == False
    assert 'Normal' in res['prediction']
    print(f"Test 4 Passed! API JSON response: {res['prediction']} ({res['confidence']}%)")

    print('=== Test 5: Empty file upload ===')
    r = client.post('/upload', data={}, content_type='multipart/form-data')
    assert 'Please choose a valid MRI image file!' in r.get_data(as_text=True)
    print('Test 5 Passed: Empty file handled gracefully!')

    print('ALL PREDICTION AND UPLOAD TESTS PASSED SUCCESSFULLY!')

if __name__ == '__main__':
    run_tests()

