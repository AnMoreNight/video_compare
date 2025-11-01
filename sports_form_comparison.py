"""
スポーツフォーム比較AI
2つの動作映像を比較し、ピクセルレベルで差分をヒートマップ化
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


class SportsFormComparison:
    def __init__(self):
        self.feature_params = dict(
            maxCorners=100,
            qualityLevel=0.3,
            minDistance=7,
            blockSize=7
        )
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )

    def normalize_brightness(self, frame):
        """輝度正規化によるノイズ除去"""
        # グレースケール変換
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        
        # ヒストグラム均等化
        normalized = cv2.equalizeHist(gray)
        
        return normalized

    def remove_background(self, frame, background_frame=None):
        """背景差分によるノイズ除去"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        
        if background_frame is not None:
            bg_gray = cv2.cvtColor(background_frame, cv2.COLOR_BGR2GRAY) if len(background_frame.shape) == 3 else background_frame
            diff = cv2.absdiff(gray, bg_gray)
            _, mask = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
            return cv2.bitwise_and(gray, mask)
        
        return gray

    def extract_features(self, frame):
        """特徴点抽出（Lucas-Kanade法用）"""
        gray = self.normalize_brightness(frame)
        features = cv2.goodFeaturesToTrack(gray, mask=None, **self.feature_params)
        return gray, features

    def calculate_optical_flow(self, frame1, frame2):
        """Optical Flow計算（Lucas-Kanade法）"""
        # 輝度正規化
        gray1 = self.normalize_brightness(frame1)
        gray2 = self.normalize_brightness(frame2)
        
        # 特徴点抽出
        p0 = cv2.goodFeaturesToTrack(gray1, mask=None, **self.feature_params)
        
        if p0 is None or len(p0) == 0:
            return None, None
        
        # Optical Flow計算
        p1, st, err = cv2.calcOpticalFlowPyrLK(gray1, gray2, p0, None, **self.lk_params)
        
        # 有効な特徴点を選択
        good_new = p1[st == 1]
        good_old = p0[st == 1]
        
        return good_old, good_new

    def synchronize_frames(self, video1, video2):
        """フレーム同期（特徴点追跡による時間軸自動補正）"""
        # 最初のフレームで特徴点マッチング
        ret1, frame1 = video1.read()
        ret2, frame2 = video2.read()
        
        if not ret1 or not ret2:
            return None, None
        
        gray1, features1 = self.extract_features(frame1)
        gray2, features2 = self.extract_features(frame2)
        
        # 特徴点の対応を取る（簡易版：位置ベース）
        # 実際の実装では、より高度なマッチングを使用
        
        return frame1, frame2

    def calculate_pixel_difference(self, frame1, frame2):
        """ピクセルレベル差分計算"""
        # サイズ統一
        h1, w1 = frame1.shape[:2]
        h2, w2 = frame2.shape[:2]
        
        if h1 != h2 or w1 != w2:
            frame2 = cv2.resize(frame2, (w1, h1))
        
        # 輝度正規化
        gray1 = self.normalize_brightness(frame1)
        gray2 = self.normalize_brightness(frame2)
        
        # 背景差分適用
        gray1 = self.remove_background(frame1)
        gray2 = self.remove_background(frame2)
        
        # 差分計算
        diff = cv2.absdiff(gray1, gray2)
        
        # ガウシアンブラーでノイズ除去
        diff = cv2.GaussianBlur(diff, (5, 5), 0)
        
        return diff

    def create_heatmap(self, diff, alpha=0.6):
        """ヒートマップ生成"""
        # 正規化
        diff_norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        
        # カラーマップ適用
        heatmap = cv2.applyColorMap(diff_norm, cv2.COLORMAP_JET)
        
        return heatmap

    def compare_videos(self, video_path1, video_path2, output_path="output_comparison.mp4"):
        """2つの動画を比較し、ヒートマップ動画を生成"""
        cap1 = cv2.VideoCapture(video_path1)
        cap2 = cv2.VideoCapture(video_path2)
        
        if not cap1.isOpened() or not cap2.isOpened():
            print("Error: 動画ファイルを開けませんでした")
            return False
        
        # 動画情報取得
        fps = int(cap1.get(cv2.CAP_PROP_FPS))
        width = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # 出力動画設定
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
        # 背景フレーム取得（最初のフレームを使用）
        ret, bg_frame1 = cap1.read()
        ret, bg_frame2 = cap2.read()
        cap1.set(cv2.CAP_PROP_POS_FRAMES, 0)
        cap2.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        while True:
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()
            
            if not ret1 or not ret2:
                break
            
            # Optical Flow計算
            old_points, new_points = self.calculate_optical_flow(frame1, frame2)
            
            # ピクセル差分計算
            diff = self.calculate_pixel_difference(frame1, frame2)
            
            # ヒートマップ生成
            heatmap = self.create_heatmap(diff)
            
            # 元のフレームとヒートマップをオーバーレイ
            if old_points is not None and new_points is not None:
                # 動きベクトルを描画
                for i, (old, new) in enumerate(zip(old_points, new_points)):
                    a, b = old.ravel().astype(int)
                    c, d = new.ravel().astype(int)
                    cv2.line(heatmap, (a, b), (c, d), (255, 255, 255), 1)
                    cv2.circle(heatmap, (a, b), 3, (255, 255, 255), -1)
            
            # オーバーレイ表示
            result = cv2.addWeighted(frame1, 1-alpha, heatmap, alpha, 0)
            
            out.write(result)
            frame_count += 1
            
            print(f"処理中: {frame_count} フレーム")
        
        cap1.release()
        cap2.release()
        out.release()
        
        print(f"完了: {output_path} に保存しました")
        return True

    def compare_frames(self, frame1_path, frame2_path, output_path="heatmap.png"):
        """2つの静止画を比較し、ヒートマップ画像を生成"""
        frame1 = cv2.imread(frame1_path)
        frame2 = cv2.imread(frame2_path)
        
        if frame1 is None or frame2 is None:
            print("Error: 画像ファイルを開けませんでした")
            return False
        
        # ピクセル差分計算
        diff = self.calculate_pixel_difference(frame1, frame2)
        
        # ヒートマップ生成
        heatmap = self.create_heatmap(diff)
        
        # 結果を保存
        cv2.imwrite(output_path, heatmap)
        print(f"ヒートマップを保存: {output_path}")
        
        # 比較画像を表示（オプション）
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Frame 1')
        axes[0].axis('off')
        
        axes[1].imshow(cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB))
        axes[1].set_title('Frame 2')
        axes[1].axis('off')
        
        axes[2].imshow(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB))
        axes[2].set_title('Heatmap (Difference)')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig('comparison_result.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print("比較結果を保存: comparison_result.png")
        return True


def main():
    """使用例"""
    comparator = SportsFormComparison()
    
    print("スポーツフォーム比較AI")
    print("=" * 50)
    
    # 動画比較の例
    comparator.compare_videos("video1.mp4", "video2.mp4", "output.mp4")
    
    # 静止画比較の例
    # comparator.compare_frames("frame1.jpg", "frame2.jpg", "heatmap.png")
    
    print("\n使用方法:")
    print("1. 動画比較: comparator.compare_videos('video1.mp4', 'video2.mp4')")
    print("2. 画像比較: comparator.compare_frames('img1.jpg', 'img2.jpg')")


if __name__ == "__main__":
    main()

