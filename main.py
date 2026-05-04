import cv2
import numpy as np
import os

class ManualMaskCreator:
    def __init__(self):
        """
        Initialize the Manual Mask Creator
        """
        self.image = None
        self.mask = None
        self.drawing = False
        self.drawing_mode = 'white'  # Default drawing mode
        self.brush_size = 5  # Default brush size

    def load_image(self, image_path):
        """
        Load the source image with enhanced error checking
        
        Args:
            image_path (str): Path to the input image
        """
        # Check if file exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        # Read image with additional error handling
        self.image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        
        if self.image is None:
            # Try reading with different flags
            self.image = cv2.imread(image_path, cv2.IMREAD_ANYCOLOR)
        
        if self.image is None:
            raise ValueError(f"Could not load image from {image_path}. Check file format and path.")
        
        # Print image details for debugging
        print(f"Image loaded successfully:")
        print(f"Image shape: {self.image.shape}")
        print(f"Image data type: {self.image.dtype}")
        
        # Create a blank mask of the same size as the image
        self.mask = np.zeros(self.image.shape[:2], dtype=np.uint8)
        
        # Create a copy of the image for drawing
        self.drawing_image = self.image.copy()

    def draw_mask(self, event, x, y, flags, param):
        """
        Mouse callback function for drawing mask
        
        Args:
            event: OpenCV mouse event
            x, y: Coordinates of the mouse
            flags: Additional event flags
            param: Additional parameters
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
        
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                # Draw on mask
                if self.drawing_mode == 'white':
                    cv2.circle(self.mask, (x, y), self.brush_size, 255, -1)
                    cv2.circle(self.drawing_image, (x, y), self.brush_size, (255, 255, 255), -1)
                else:  # Erase mode
                    cv2.circle(self.mask, (x, y), self.brush_size, 0, -1)
                    cv2.circle(self.drawing_image, (x, y), self.brush_size, self.image[y, x], -1)
        
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False

    def start_drawing(self):
        """
        Start the interactive mask drawing interface
        """
        if self.image is None:
            raise ValueError("No image loaded. Use load_image() first.")

        # Resize image if too large
        max_width = 1200
        if self.image.shape[1] > max_width:
            scale = max_width / self.image.shape[1]
            self.image = cv2.resize(self.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            self.drawing_image = self.image.copy()
            self.mask = np.zeros(self.image.shape[:2], dtype=np.uint8)

        # Window for drawing
        cv2.namedWindow('Draw Mask', cv2.WINDOW_NORMAL)  # Allow resizing
        cv2.resizeWindow('Draw Mask', 800, 600)  # Set a default window size
        cv2.setMouseCallback('Draw Mask', self.draw_mask)

        while True:
            # Display the current drawing image
            cv2.imshow('Draw Mask', self.drawing_image)
            
            # Wait for key press
            key = cv2.waitKey(1) & 0xFF
            
            # Toggle brush size
            if key == ord('='):  # Increase brush size
                self.brush_size = min(50, self.brush_size + 1)
            elif key == ord('-'):  # Decrease brush size
                self.brush_size = max(1, self.brush_size - 1)
            
            # Toggle drawing mode
            elif key == ord('w'):  # White drawing mode
                self.drawing_mode = 'white'
                print("Switched to White drawing mode")
            elif key == ord('e'):  # Erase mode
                self.drawing_mode = 'erase'
                print("Switched to Erase mode")
            
            # Save and exit
            elif key == ord('s'):  # Save mask
                self.save_mask('output_mask.png')
                break
            
            # Exit without saving
            elif key == ord('q'):  # ESC key
                break

    def save_mask(self, output_path):
        """
        Save the created mask
        
        Args:
            output_path (str): Path to save the mask image
        """
        cv2.imwrite(output_path, self.mask)
        print(f"Mask saved to {output_path}")
        cv2.destroyAllWindows()

def main():
    try:
        # Create mask creator instance
        mask_creator = ManualMaskCreator()
        
        # Load the image you want to mask
        # Make sure to use the correct path to your image
        mask_creator.load_image('sample_1.jpg')
        
        # Start interactive drawing
        mask_creator.start_drawing()
    
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()