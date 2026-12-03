import base64
import io


def data_url(image):
    buffer = io.BytesIO()
    image.save(buffer,format='JPEG',quality=92)
    return 'data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()

