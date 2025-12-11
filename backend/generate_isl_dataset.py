"""
Comprehensive ISL (Indian Sign Language) Dataset Generator

This script generates realistic hand landmark features for ISL static signs
based on the anatomical characteristics of each sign.

ISL Reference: Based on Indian Sign Language standards
Features: 71 features matching the app.py extract_features() function
"""

import pandas as pd
import numpy as np
import random
from typing import Dict, List, Tuple
import math

# Seed for reproducibility
np.random.seed(42)
random.seed(42)

# ============================================================================
# ISL SIGN DEFINITIONS
# Based on actual ISL hand configurations
# ============================================================================

# Finger indices in MediaPipe
# Thumb: 1-4 (CMC, MCP, IP, TIP)
# Index: 5-8 (MCP, PIP, DIP, TIP)
# Middle: 9-12
# Ring: 13-16
# Pinky: 17-20

# Define finger extension levels: 0=fully closed, 1=fully extended
# Format: [thumb, index, middle, ring, pinky]

ISL_SIGNS = {
    # ========== ALPHABET (A-Z) ==========
    'A': {
        'fingers': [0.3, 0, 0, 0, 0],  # Fist with thumb on side
        'thumb_position': 'side',
        'palm': 'forward',
        'description': 'Fist with thumb resting on side of index finger'
    },
    'B': {
        'fingers': [0, 1, 1, 1, 1],  # Four fingers up, thumb across palm
        'thumb_position': 'across',
        'palm': 'forward',
        'description': 'Flat hand with fingers together, thumb tucked'
    },
    'C': {
        'fingers': [0.5, 0.5, 0.5, 0.5, 0.5],  # Curved hand like C
        'thumb_position': 'opposed',
        'palm': 'side',
        'curved': True,
        'description': 'Curved hand forming C shape'
    },
    'D': {
        'fingers': [0.5, 1, 0, 0, 0],  # Index up, thumb touches middle
        'thumb_position': 'touches_middle',
        'palm': 'forward',
        'description': 'Index finger up, other fingers form circle with thumb'
    },
    'E': {
        'fingers': [0.3, 0.2, 0.2, 0.2, 0.2],  # All fingers curled, thumb across
        'thumb_position': 'across_fingers',
        'palm': 'forward',
        'compact': True,
        'description': 'All fingers curled with thumb across'
    },
    'F': {
        'fingers': [0.8, 0.8, 1, 1, 1],  # Thumb and index touch, others extended
        'thumb_position': 'touches_index',
        'palm': 'forward',
        'description': 'Index and thumb form circle, other fingers extended'
    },
    'G': {
        'fingers': [1, 1, 0, 0, 0],  # Index and thumb extended, pointing sideways
        'thumb_position': 'extended',
        'palm': 'side',
        'pointing': 'horizontal',
        'description': 'Index and thumb extended horizontally'
    },
    'H': {
        'fingers': [0.3, 1, 1, 0, 0],  # Index and middle extended horizontally
        'thumb_position': 'tucked',
        'palm': 'side',
        'horizontal': True,
        'description': 'Index and middle fingers extended sideways'
    },
    'I': {
        'fingers': [0, 0, 0, 0, 1],  # Only pinky extended
        'thumb_position': 'across',
        'palm': 'forward',
        'description': 'Only pinky finger extended'
    },
    'J': {
        'fingers': [0, 0, 0, 0, 1],  # Like I but with motion (static same as I)
        'thumb_position': 'across',
        'palm': 'forward',
        'description': 'Pinky extended (J involves motion)'
    },
    'K': {
        'fingers': [0.8, 1, 1, 0, 0],  # Index and middle in V, thumb between
        'thumb_position': 'between_index_middle',
        'palm': 'forward',
        'spread': True,
        'description': 'Index and middle spread, thumb touches middle finger'
    },
    'L': {
        'fingers': [1, 1, 0, 0, 0],  # Thumb and index form L
        'thumb_position': 'perpendicular',
        'palm': 'side',
        'l_shape': True,
        'description': 'Thumb and index extended at right angle'
    },
    'M': {
        'fingers': [0.2, 0.3, 0.3, 0.3, 0],  # Three fingers over thumb
        'thumb_position': 'under_fingers',
        'palm': 'down',
        'description': 'Index, middle, ring over thumb'
    },
    'N': {
        'fingers': [0.2, 0.3, 0.3, 0, 0],  # Two fingers over thumb
        'thumb_position': 'under_fingers',
        'palm': 'down',
        'description': 'Index and middle over thumb'
    },
    'O': {
        'fingers': [0.6, 0.6, 0.6, 0.6, 0.6],  # All fingers touch thumb forming O
        'thumb_position': 'touching_all',
        'palm': 'side',
        'circle': True,
        'description': 'All fingertips touch thumb forming O'
    },
    'P': {
        'fingers': [0.8, 1, 1, 0, 0],  # Like K but pointing down
        'thumb_position': 'between_index_middle',
        'palm': 'down',
        'pointing': 'down',
        'description': 'Like K but hand points downward'
    },
    'Q': {
        'fingers': [1, 1, 0, 0, 0],  # Thumb and index pointing down
        'thumb_position': 'extended',
        'palm': 'down',
        'pointing': 'down',
        'description': 'Thumb and index point downward'
    },
    'R': {
        'fingers': [0.2, 1, 1, 0, 0],  # Index and middle crossed
        'thumb_position': 'tucked',
        'palm': 'forward',
        'crossed': True,
        'description': 'Index and middle fingers crossed'
    },
    'S': {
        'fingers': [0.3, 0, 0, 0, 0],  # Fist with thumb over fingers
        'thumb_position': 'over_fingers',
        'palm': 'forward',
        'fist': True,
        'description': 'Closed fist with thumb across fingers'
    },
    'T': {
        'fingers': [0.5, 0.2, 0, 0, 0],  # Thumb between index and middle
        'thumb_position': 'between_index_middle_inside',
        'palm': 'forward',
        'description': 'Thumb tucked between index and middle'
    },
    'U': {
        'fingers': [0, 1, 1, 0, 0],  # Index and middle together up
        'thumb_position': 'across',
        'palm': 'forward',
        'together': True,
        'description': 'Index and middle together pointing up'
    },
    'V': {
        'fingers': [0, 1, 1, 0, 0],  # Index and middle spread (peace sign)
        'thumb_position': 'across',
        'palm': 'forward',
        'spread': True,
        'description': 'Index and middle spread in V shape'
    },
    'W': {
        'fingers': [0, 1, 1, 1, 0],  # Three fingers spread
        'thumb_position': 'across',
        'palm': 'forward',
        'spread': True,
        'description': 'Index, middle, ring spread'
    },
    'X': {
        'fingers': [0.3, 0.5, 0, 0, 0],  # Index bent like hook
        'thumb_position': 'side',
        'palm': 'side',
        'hooked': True,
        'description': 'Index finger bent at middle joint'
    },
    'Y': {
        'fingers': [1, 0, 0, 0, 1],  # Thumb and pinky extended (hang loose)
        'thumb_position': 'extended',
        'palm': 'forward',
        'description': 'Thumb and pinky extended'
    },
    'Z': {
        'fingers': [0, 1, 0, 0, 0],  # Index extended (Z involves motion)
        'thumb_position': 'across',
        'palm': 'forward',
        'description': 'Index finger extended (Z involves motion)'
    },
    
    # ========== NUMBERS (0-9) ==========
    '0': {
        'fingers': [0.6, 0.6, 0.6, 0.6, 0.6],  # Same as O
        'thumb_position': 'touching_all',
        'palm': 'forward',
        'circle': True,
        'description': 'All fingertips touch thumb forming 0'
    },
    '1': {
        'fingers': [0, 1, 0, 0, 0],  # Index up
        'thumb_position': 'across',
        'palm': 'forward',
        'description': 'Index finger extended'
    },
    '2': {
        'fingers': [0, 1, 1, 0, 0],  # Index and middle spread
        'thumb_position': 'across',
        'palm': 'forward',
        'spread': True,
        'description': 'Index and middle spread'
    },
    '3': {
        'fingers': [1, 1, 1, 0, 0],  # Thumb, index, middle extended
        'thumb_position': 'extended',
        'palm': 'forward',
        'description': 'Thumb, index, middle extended'
    },
    '4': {
        'fingers': [0, 1, 1, 1, 1],  # Four fingers up
        'thumb_position': 'across',
        'palm': 'forward',
        'description': 'Four fingers extended'
    },
    '5': {
        'fingers': [1, 1, 1, 1, 1],  # All fingers spread
        'thumb_position': 'extended',
        'palm': 'forward',
        'spread': True,
        'description': 'All five fingers spread'
    },
    '6': {
        'fingers': [1, 0, 0, 0, 1],  # Thumb and pinky (like Y)
        'thumb_position': 'extended',
        'palm': 'forward',
        'description': 'Thumb and pinky extended'
    },
    '7': {
        'fingers': [1, 0, 0, 1, 1],  # Thumb, ring, pinky
        'thumb_position': 'extended',
        'palm': 'forward',
        'description': 'Thumb, ring, pinky extended'
    },
    '8': {
        'fingers': [1, 0, 1, 1, 1],  # Thumb, middle, ring, pinky
        'thumb_position': 'extended',
        'palm': 'forward',
        'description': 'Thumb, middle, ring, pinky extended'
    },
    '9': {
        'fingers': [0.8, 0.8, 0, 0, 0],  # Thumb and index touch (like F but alone)
        'thumb_position': 'touches_index',
        'palm': 'forward',
        'description': 'Thumb and index form circle'
    },
}


class ISLDatasetGenerator:
    """Generate realistic ISL hand landmark features"""
    
    def __init__(self):
        self.column_names = self._get_column_names()
        
    def _get_column_names(self) -> List[str]:
        """Get column names matching the existing dataset format"""
        columns = ['Gesture_Name', 'Is_Double_Hand', 'Right_Hand_Present']
        
        # Right hand features (34 features)
        right_features = [
            'Right_Distance_Wrist_to_Index_Tip', 'Right_Distance_Wrist_to_Middle_Tip',
            'Right_Distance_Wrist_to_Ring_Tip', 'Right_Distance_Wrist_to_Pinky_Tip',
            'Right_Distance_Thumb_Tip_to_Index_Tip', 'Right_Distance_Index_Tip_to_Pinky_Tip',
            'Right_Angle_Wrist_Index_Angle', 'Right_Angle_Wrist_Middle_Angle',
            'Right_Angle_Wrist_Ring_Angle', 'Right_Angle_Wrist_Pinky_Angle',
            'Right_Angle_Index_Middle_Ring_Angle',
            'Right_Bounding_Box_Min_X', 'Right_Bounding_Box_Min_Y',
            'Right_Bounding_Box_Max_X', 'Right_Bounding_Box_Max_Y',
            'Right_Finger_Spread_Thumb_to_Index', 'Right_Finger_Spread_Index_to_Middle',
            'Right_Finger_Spread_Middle_to_Ring', 'Right_Finger_Spread_Ring_to_Pinky',
            'Right_Orientation_Palm_Orientation', 'Right_Orientation_Index_Orientation',
            'Right_Finger_Flexion_Thumb_Flexion', 'Right_Finger_Flexion_Index_Flexion',
            'Right_Finger_Flexion_Middle_Flexion', 'Right_Finger_Flexion_Ring_Flexion',
            'Right_Finger_Flexion_Pinky_Flexion',
            'Right_Tip_To_Palm_Thumb_Tip_To_Palm', 'Right_Tip_To_Palm_Index_Tip_To_Palm',
            'Right_Tip_To_Palm_Middle_Tip_To_Palm', 'Right_Tip_To_Palm_Ring_Tip_To_Palm',
            'Right_Tip_To_Palm_Pinky_Tip_To_Palm',
            'Right_3D_Features_Z_Range', 'Right_3D_Features_Mean_Z', 'Right_3D_Features_Z_StdDev'
        ]
        columns.extend(right_features)
        
        columns.append('Left_Hand_Present')
        
        # Left hand features (34 features)
        left_features = [f.replace('Right_', 'Left_') for f in right_features]
        columns.extend(left_features)
        
        return columns
    
    def _add_noise(self, value: float, noise_level: float = 0.05) -> float:
        """Add Gaussian noise to a value"""
        return value + np.random.normal(0, noise_level * abs(value) + 0.01)
    
    def _generate_hand_features(self, sign_config: Dict, variation: int = 0) -> List[float]:
        """Generate 34 hand features based on sign configuration"""
        
        fingers = sign_config['fingers']  # [thumb, index, middle, ring, pinky]
        thumb, index, middle, ring, pinky = fingers
        
        # Add variation
        variation_factor = 1.0 + (variation % 5 - 2) * 0.08  # -16% to +16%
        
        # Noise function
        noise = lambda base=0.05: np.random.normal(0, base)
        
        features = []
        
        # ===== 1. Distances (6 features) =====
        # Distance from wrist to fingertips (normalized by hand size ~1.0)
        base_extended = 0.85  # Extended finger distance
        base_closed = 0.35    # Closed finger distance
        
        # Wrist to Index Tip
        idx_dist = base_closed + (base_extended - base_closed) * index
        features.append(self._add_noise(idx_dist * variation_factor))
        
        # Wrist to Middle Tip
        mid_dist = base_closed + (base_extended - base_closed) * middle
        features.append(self._add_noise(mid_dist * variation_factor * 1.05))
        
        # Wrist to Ring Tip
        ring_dist = base_closed + (base_extended - base_closed) * ring
        features.append(self._add_noise(ring_dist * variation_factor * 0.98))
        
        # Wrist to Pinky Tip
        pinky_dist = base_closed + (base_extended - base_closed) * pinky
        features.append(self._add_noise(pinky_dist * variation_factor * 0.9))
        
        # Thumb Tip to Index Tip distance
        thumb_idx_base = 0.6 if thumb > 0.5 and index > 0.5 else 0.15
        if sign_config.get('thumb_position') in ['touches_index', 'touching_all']:
            thumb_idx_base = 0.05
        elif sign_config.get('l_shape'):
            thumb_idx_base = 0.7
        features.append(self._add_noise(thumb_idx_base * variation_factor, 0.08))
        
        # Index Tip to Pinky Tip distance
        if sign_config.get('spread'):
            idx_pinky = 0.55
        elif sign_config.get('together'):
            idx_pinky = 0.12
        else:
            idx_pinky = 0.35
        features.append(self._add_noise(idx_pinky * variation_factor))
        
        # ===== 2. Angles (5 features) =====
        # Wrist-MCP-Tip angles for each finger
        angle_extended = 165  # Nearly straight
        angle_closed = 45     # Bent
        
        # Wrist-Index angle
        idx_angle = angle_closed + (angle_extended - angle_closed) * index
        features.append(self._add_noise(idx_angle, 5))
        
        # Wrist-Middle angle
        mid_angle = angle_closed + (angle_extended - angle_closed) * middle
        features.append(self._add_noise(mid_angle, 5))
        
        # Wrist-Ring angle
        ring_angle = angle_closed + (angle_extended - angle_closed) * ring
        features.append(self._add_noise(ring_angle, 5))
        
        # Wrist-Pinky angle
        pinky_angle = angle_closed + (angle_extended - angle_closed) * pinky
        features.append(self._add_noise(pinky_angle, 5))
        
        # Index-Middle-Ring angle (spread indicator)
        if sign_config.get('spread'):
            imr_angle = 120 + noise(10)
        else:
            imr_angle = 165 + noise(8)
        features.append(imr_angle)
        
        # ===== 3. Bounding Box (4 features) =====
        # Normalized coordinates (0-1)
        bbox_size = 0.3 + 0.15 * max(fingers)  # Larger when fingers extended
        center_x = 0.5 + noise(0.1)
        center_y = 0.5 + noise(0.1)
        
        features.append(center_x - bbox_size/2)  # Min X
        features.append(center_y - bbox_size/2)  # Min Y
        features.append(center_x + bbox_size/2)  # Max X
        features.append(center_y + bbox_size/2)  # Max Y
        
        # ===== 4. Finger Spreads (4 features) =====
        spread_base = 0.08 if sign_config.get('together') else 0.15
        if sign_config.get('spread'):
            spread_base = 0.22
            
        # Thumb to Index spread
        features.append(self._add_noise(spread_base * 1.5 * variation_factor))
        # Index to Middle spread
        features.append(self._add_noise(spread_base * variation_factor))
        # Middle to Ring spread
        features.append(self._add_noise(spread_base * 0.9 * variation_factor))
        # Ring to Pinky spread
        features.append(self._add_noise(spread_base * 0.85 * variation_factor))
        
        # ===== 5. Orientation (2 features) =====
        palm = sign_config.get('palm', 'forward')
        if palm == 'forward':
            palm_orient = -1.5 + noise(0.2)
        elif palm == 'side':
            palm_orient = 0.0 + noise(0.3)
        elif palm == 'down':
            palm_orient = 1.5 + noise(0.2)
        else:
            palm_orient = noise(0.5)
        
        features.append(palm_orient)
        features.append(palm_orient - 0.2 + noise(0.15))  # Index orientation
        
        # ===== 6. Finger Flexion (5 features) =====
        # Angle at PIP joint: 180 = straight, 90 = bent
        flexion_straight = 170
        flexion_bent = 60
        
        if sign_config.get('hooked'):
            # Special case: bent at middle joint
            idx_flexion = 90
        else:
            idx_flexion = flexion_bent + (flexion_straight - flexion_bent) * index
            
        features.append(self._add_noise(flexion_bent + (flexion_straight - flexion_bent) * thumb, 8))
        features.append(self._add_noise(idx_flexion, 8))
        features.append(self._add_noise(flexion_bent + (flexion_straight - flexion_bent) * middle, 8))
        features.append(self._add_noise(flexion_bent + (flexion_straight - flexion_bent) * ring, 8))
        features.append(self._add_noise(flexion_bent + (flexion_straight - flexion_bent) * pinky, 8))
        
        # ===== 7. Tip to Palm Distance (5 features) =====
        tip_palm_extended = 0.9
        tip_palm_closed = 0.25
        
        features.append(self._add_noise(tip_palm_closed + (tip_palm_extended - tip_palm_closed) * thumb * variation_factor))
        features.append(self._add_noise(tip_palm_closed + (tip_palm_extended - tip_palm_closed) * index * variation_factor))
        features.append(self._add_noise(tip_palm_closed + (tip_palm_extended - tip_palm_closed) * middle * variation_factor))
        features.append(self._add_noise(tip_palm_closed + (tip_palm_extended - tip_palm_closed) * ring * variation_factor))
        features.append(self._add_noise(tip_palm_closed + (tip_palm_extended - tip_palm_closed) * pinky * variation_factor))
        
        # ===== 8. 3D Features (3 features) =====
        z_range = 0.15 + 0.1 * max(fingers) + noise(0.03)
        z_mean = -0.05 + noise(0.02)
        z_std = 0.04 + 0.02 * np.std(fingers) + noise(0.01)
        
        features.append(z_range)
        features.append(z_mean)
        features.append(z_std)
        
        return features
    
    def generate_sample(self, sign_name: str, variation: int = 0) -> Dict:
        """Generate a single sample for a sign"""
        sign_config = ISL_SIGNS[sign_name]
        
        row = {
            'Gesture_Name': sign_name,
            'Is_Double_Hand': 0,
            'Right_Hand_Present': 1
        }
        
        # Generate right hand features
        right_features = self._generate_hand_features(sign_config, variation)
        right_feature_names = [c for c in self.column_names if c.startswith('Right_') and c != 'Right_Hand_Present']
        
        for name, value in zip(right_feature_names, right_features):
            row[name] = value
        
        # Left hand not present for single-hand signs
        row['Left_Hand_Present'] = 0
        left_feature_names = [c for c in self.column_names if c.startswith('Left_') and c != 'Left_Hand_Present']
        for name in left_feature_names:
            row[name] = 0.0
        
        return row
    
    def generate_dataset(self, samples_per_sign: int = 150) -> pd.DataFrame:
        """Generate complete dataset"""
        all_samples = []
        
        for sign_name in ISL_SIGNS.keys():
            print(f"Generating {samples_per_sign} samples for sign: {sign_name}")
            for i in range(samples_per_sign):
                sample = self.generate_sample(sign_name, variation=i)
                all_samples.append(sample)
        
        df = pd.DataFrame(all_samples)
        
        # Ensure column order matches
        df = df[self.column_names]
        
        return df


def main():
    """Generate and save the ISL dataset"""
    generator = ISLDatasetGenerator()
    
    # Generate 150 samples per sign for better training
    df = generator.generate_dataset(samples_per_sign=150)
    
    print(f"\n=== Dataset Generated ===")
    print(f"Total samples: {len(df)}")
    print(f"Signs: {sorted(df['Gesture_Name'].unique().tolist())}")
    print(f"Samples per sign: {df['Gesture_Name'].value_counts().iloc[0]}")
    
    # Save the dataset
    output_path = 'hand_gesture_dataset.csv'
    df.to_csv(output_path, index=False)
    print(f"\nDataset saved to: {output_path}")
    
    return df


if __name__ == '__main__':
    main()
