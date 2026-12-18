// jsteg-cover: re-encode a JPEG with jsteg's own encoder and NO payload.
//
// jsteg decodes the input and writes a new JPEG (Go encoder, quality 75, 4:2:0). Its stego
// files are therefore double-compressed; this helper makes the matched cover (same decoder,
// same encoder, same settings, no message), so an evaluation compares like with like.
// Built inside the stego-gen container only (tools/stego-gen/Dockerfile); never shipped.
package main

import (
	"bufio"
	"image/jpeg"
	"log"
	"os"

	"lukechampine.com/jsteg"
)

func main() {
	log.SetFlags(0)
	if len(os.Args) != 3 {
		log.Fatalln("usage: jsteg-cover in.jpg out.jpg")
	}
	in, err := os.Open(os.Args[1])
	if err != nil {
		log.Fatalln(err)
	}
	defer in.Close()
	img, err := jpeg.Decode(in)
	if err != nil {
		log.Fatalln("could not decode jpeg:", err)
	}
	f, err := os.Create(os.Args[2])
	if err != nil {
		log.Fatalln(err)
	}
	w := bufio.NewWriter(f)
	if err := jsteg.Hide(w, img, nil, nil); err != nil {
		log.Fatalln(err)
	}
	if err := w.Flush(); err != nil {
		log.Fatalln(err)
	}
	if err := f.Close(); err != nil {
		log.Fatalln(err)
	}
}
