import os
import sys
import subprocess

def main():
    """
    Simple wrapper script to make it easy to use the English to Hindi translator.
    """
    print("English to Hindi Translator")
    print("===========================")
    
    # Check if output directory exists
    if not os.path.exists('output'):
        print("Error: No trained model found. Please train the model first.")
        print("Run: python train_with_tsv.py --model_type lstm --attention")
        return
    
    # Check if model file exists
    model_path = os.path.join('output', 'best-model.pt')
    if not os.path.exists(model_path):
        model_path = os.path.join('output', 'final-model.pt')
        if not os.path.exists(model_path):
            print("Error: No trained model found. Please train the model first.")
            print("Run: python train_with_tsv.py --model_type lstm --attention")
            return
    
    # Check for command-line arguments
    if len(sys.argv) > 1:
        # Use the provided text as input
        text = ' '.join(sys.argv[1:])
        cmd = ['python', 'translate.py', '--input', text]
        subprocess.run(cmd)
    else:
        # Run in interactive mode
        print("Starting interactive mode. Type 'quit' to exit.")
        subprocess.run(['python', 'translate.py'])

if __name__ == "__main__":
    main()
