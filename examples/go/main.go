package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
)

func fetchNetworkImage() ([]byte, error) {
	imageURL := "https://www.akc.org/wp-content/uploads/2017/11/Greyhound-running.jpg"

	response, err := http.Get(imageURL)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()

	if response.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("image download failed: %s", response.Status)
	}

	return io.ReadAll(response.Body)
}

func classifyImage(image []byte) error {
	endpoint := "http://localhost:8000/api/classify"

	params := url.Values{}
	params.Set("label", "high")
	params.Set("score_threshold", "0.1")
	params.Set("every_n_frame", "3")

	var body bytes.Buffer
	writer := multipart.NewWriter(&body)

	part, err := writer.CreateFormFile("file", "example.jpg")
	if err != nil {
		return err
	}

	if _, err := part.Write(image); err != nil {
		return err
	}

	if err := writer.Close(); err != nil {
		return err
	}

	req, err := http.NewRequest(
		http.MethodPost,
		endpoint+"?"+params.Encode(),
		&body,
	)
	if err != nil {
		return err
	}

	req.Header.Set("Content-Type", writer.FormDataContentType())
	req.Header.Set("Accept", "application/json")
	req.Header.Set("X-API-Key", "example")

	client := &http.Client{}

	response, err := client.Do(req)
	if err != nil {
		return err
	}
	defer response.Body.Close()

	responseBody, err := io.ReadAll(response.Body)
	if err != nil {
		return err
	}

	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("API error: %s\n%s", response.Status, responseBody)
	}

	var prettyJSON bytes.Buffer

	if err := json.Indent(&prettyJSON, responseBody, "", "  "); err != nil {
		fmt.Println(string(responseBody))
		return nil
	}

	fmt.Println("================================")
	fmt.Println(prettyJSON.String())
	fmt.Println("================================")

	return nil
}

func main() {
	image, err := fetchNetworkImage()
	if err != nil {
		panic(err)
	}

	if err := classifyImage(image); err != nil {
		panic(err)
	}
}
