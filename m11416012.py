import cv2
import sys

# --- 參數設定 ---
# 請將此路徑更改為您電腦中 Haar Cascade xml 的實際位置
CASCADE_PATH = 'haarcascade_frontalface_default.xml'
# 請將此改為您要測試的照片檔名
IMAGE_PATH = ('test-2.jpg')


def anonymize_face_pixelate(image, blocks=10):
    """
    對輸入的影像區域進行馬賽克處理 (Pixelation)
    :param image: 原始人臉區域 (ROI)
    :param blocks: 馬賽克塊的數量 (數值越小，馬賽克越粗)
    :return: 處理後的影像
    """
    (h, w) = image.shape[:2]
    xSteps = np.linspace(0, w, blocks + 1, dtype="int")
    ySteps = np.linspace(0, h, blocks + 1, dtype="int")

    # 簡單的馬賽克邏輯：縮小後再放大
    # 1. 縮小影像 (Downscale)
    small_img = cv2.resize(image, (blocks, blocks), interpolation=cv2.INTER_LINEAR)
    # 2. 放大回原尺寸 (Upscale)，使用最近鄰插值 (Nearest Neighbor) 造成鋸齒感
    pixelated_img = cv2.resize(small_img, (w, h), interpolation=cv2.INTER_NEAREST)

    return pixelated_img


def anonymize_face_blur(image, kernel_size=(99, 99)):
    """
    對輸入的影像區域進行高斯模糊 (Gaussian Blur)
    :param image: 原始人臉區域 (ROI)
    :param kernel_size: 模糊核大小，必須是奇數
    :return: 處理後的影像
    """
    return cv2.GaussianBlur(image, kernel_size, 10)


def main():
    # 1. 載入 Haar Cascade 模型
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

    if face_cascade.empty():
        print("錯誤：無法載入 XML 分類器，請檢查路徑。")
        sys.exit()

    # 2. 讀取影像
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        print(f"錯誤：無法讀取圖片 {IMAGE_PATH}")
        sys.exit()

    # 建立一個副本用於顯示結果，保留原圖做對比
    result_img = img.copy()

    # 3. 轉為灰階 (提升偵測效率)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 4. 偵測人臉
    # scaleFactor: 圖像縮放比例, minNeighbors: 每個候選矩形需保留的鄰居個數
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=2 ,minSize=(10, 10))

    print(f"偵測到 {len(faces)} 張人臉。")

    # 5. 針對每一張偵測到的人臉進行處理
    for (x, y, w, h) in faces:
        # 取出人臉區域 (Region of Interest, ROI)
        face_roi = result_img[y:y + h, x:x + w]

        # --- 選擇處理方式 (A或B擇一) ---

        # 方式 A: 馬賽克效果 (Pixelate) - 推薦使用，隱私效果較好
        anonymized_face = anonymize_face_pixelate(face_roi, blocks=10)

        # 方式 B: 高斯模糊 (Gaussian Blur) - 若要使用此行，請註解掉上面那行
        # anonymized_face = anonymize_face_blur(face_roi)

        # 6. 將處理後的區域貼回原圖
        result_img[y:y + h, x:x + w] = anonymized_face



    # 7. 顯示結果
    cv2.imshow('Original Image', img)
    cv2.imshow('Face Anonymization Result', result_img)

    # 等待按鍵按下後關閉視窗 (按 's' 存檔)
    key = cv2.waitKey(0)
    if key == ord('s'):
        cv2.imwrite('result_output.jpg', result_img)
        print("結果已儲存為 result_output.jpg")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    import numpy as np  # 確保 numpy 有被匯入

    main()