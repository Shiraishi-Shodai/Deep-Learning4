text = "あ"

# Shift_JISに変換
encoded = text.encode("shift_jis")

print(encoded.hex(" "))
print(f"1バイト目: {encoded[0]:#04x}")
print(f"2バイト目: {encoded[1]:#04x}")